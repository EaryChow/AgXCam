package com.agx.camera.burst

import android.app.Activity
import android.content.SharedPreferences
import android.graphics.Color
import android.os.Handler
import android.text.InputFilter
import android.text.InputType
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import com.agx.camera.MainActivity
import com.agx.camera.camera.AutofocusController
import com.agx.camera.camera.Camera2Manager
import com.agx.camera.camera.LensManager
import com.agx.camera.camera.ShutterController
import com.agx.camera.gpu.PreviewRenderer

/**
 * Temporary entry point for the multi-exposure RAW burst data collection.
 *
 * The whole implementation is compiled only with -PenableMultiExposureBurst.
 * The developer UI is installed programmatically into the Developer Settings
 * container. The two call sites in MainActivity are marked BURST_HOOK and are
 * intentionally separate from the Gradle flag.
 *
 * This path saves noisy DNGs only. It does not merge, write a clean DNG, or zip
 * the result.
 */
object BurstFeature {
    private const val TAG = "BurstFeature"
    private const val UI_TAG = "agx_multi_exposure_burst_ui"

    private var controller: BurstCaptureController? = null
    private var checkbox: CheckBox? = null
    private var framesInput: EditText? = null
    private var groupsInput: EditText? = null
    private var statusView: TextView? = null

    fun installSettings(
        activity: Activity,
        container: LinearLayout,
        prefs: SharedPreferences
    ) {
        if (container.findViewWithTag<View>(UI_TAG) != null) return

        val density = activity.resources.displayMetrics.density
        val horizontal = (8 * density).toInt()
        val vertical = (4 * density).toInt()

        val check = CheckBox(activity).apply {
            tag = UI_TAG
            text = "Multi-exposure RAW burst"
            setTextColor(Color.WHITE)
            textSize = 13f
            isChecked = prefs.getBoolean(BurstSettings.PREF_ENABLED, false)
            setPadding(horizontal, vertical, horizontal, 0)
        }
        val framesLabel = TextView(activity).apply {
            text = "Frames per exposure (3-100)"
            setTextColor(0xFFAAAAAA.toInt())
            textSize = 11f
            setPadding(horizontal, vertical, horizontal, 0)
        }
        val frames = EditText(activity).apply {
            tag = "agx_multi_exposure_burst_frames"
            setText(BurstSettings.framesPerExposure(prefs).toString())
            inputType = InputType.TYPE_CLASS_NUMBER
            filters = arrayOf(InputFilter.LengthFilter(3))
            imeOptions = EditorInfo.IME_ACTION_DONE
            textSize = 13f
            setTextColor(Color.WHITE)
            setPadding(horizontal, 0, horizontal, 0)
        }
        val groupsLabel = TextView(activity).apply {
            text = "Exposure groups above baseline (1-4)"
            setTextColor(0xFFAAAAAA.toInt())
            textSize = 11f
            setPadding(horizontal, vertical, horizontal, 0)
        }
        val groups = EditText(activity).apply {
            tag = "agx_multi_exposure_burst_groups"
            setText(BurstSettings.groupsAboveBaseline(prefs).toString())
            inputType = InputType.TYPE_CLASS_NUMBER
            filters = arrayOf(InputFilter.LengthFilter(1))
            imeOptions = EditorInfo.IME_ACTION_DONE
            textSize = 13f
            setTextColor(Color.WHITE)
            setPadding(horizontal, 0, horizontal, 0)
        }
        val status = TextView(activity).apply {
            setTextColor(0xFFAAAAAA.toInt())
            textSize = 11f
            setPadding(horizontal, vertical, horizontal, vertical)
        }

        fun renderStatus() {
            val framesPerGroup = BurstSettings.framesPerExposure(prefs)
            val groupsAbove = BurstSettings.groupsAboveBaseline(prefs)
            status.text = if (check.isChecked) {
                "Burst: on - $framesPerGroup frames x ${groupsAbove + 1} exposure groups " +
                    "(baseline + $groupsAbove above; +3 EV per step)"
            } else {
                "Burst: off - noisy RAW DNGs only"
            }
        }

        fun commitFrames() {
            syncFrames(prefs)
            renderStatus()
        }

        fun commitGroups() {
            syncGroups(prefs)
            renderStatus()
        }

        check.setOnCheckedChangeListener { _, checked ->
            prefs.edit().putBoolean(BurstSettings.PREF_ENABLED, checked).apply()
            renderStatus()
            com.agx.camera.CrashLogger.log(TAG, "multi-exposure burst enabled=$checked")
        }
        frames.setOnFocusChangeListener { _, hasFocus ->
            if (!hasFocus) commitFrames()
        }
        groups.setOnFocusChangeListener { _, hasFocus ->
            if (!hasFocus) commitGroups()
        }
        frames.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_DONE) {
                commitFrames()
                true
            } else {
                false
            }
        }
        groups.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_DONE) {
                commitGroups()
                true
            } else {
                false
            }
        }
        renderStatus()

        container.orientation = LinearLayout.VERTICAL
        container.addView(check)
        container.addView(framesLabel)
        container.addView(frames)
        container.addView(groupsLabel)
        container.addView(groups)
        container.addView(status)
        container.visibility = View.VISIBLE

        checkbox = check
        framesInput = frames
        groupsInput = groups
        statusView = status
    }

    /**
     * Returns true when the burst owns this shutter press. Returns false when
     * the feature is off or the camera is not in the RAW path, so the normal
     * capture path continues.
     */
    internal fun startIfEnabled(
        activity: MainActivity,
        prefs: SharedPreferences,
        camera2Manager: Camera2Manager,
        lensManager: LensManager,
        previewRenderer: PreviewRenderer,
        session: MainActivity.CaptureSession,
        shutterController: ShutterController,
        autofocusController: AutofocusController,
        mainHandler: Handler,
        isManualMode: Boolean,
        restoreAutoExposure: () -> Unit,
        restoreManualExposure: (Int, Long) -> Unit,
        onDone: () -> Unit
    ): Boolean {
        if (!prefs.getBoolean(BurstSettings.PREF_ENABLED, false)) return false

        if (controller != null) {
            Toast.makeText(activity, "Burst already running", Toast.LENGTH_SHORT).show()
            return true
        }

        if (!previewRenderer.useBayerPath || camera2Manager.rawSize.width <= 0) {
            Toast.makeText(
                activity,
                "Multi-exposure burst needs the RAW sensor stream",
                Toast.LENGTH_LONG
            ).show()
            return false
        }

        // Commit any still-focused editor value before reading the plan, so the
        // capture always uses the numbers currently shown in Developer Settings.
        val framesPerExposure = syncFrames(prefs)
        val groupsAboveBaseline = syncGroups(prefs)

        val burst = BurstCaptureController(
            activity = activity,
            camera2Manager = camera2Manager,
            lensManager = lensManager,
            session = session,
            shutterController = shutterController,
            autofocusController = autofocusController,
            mainHandler = mainHandler,
            isManualMode = isManualMode,
            restoreAutoExposure = restoreAutoExposure,
            restoreManualExposure = restoreManualExposure,
            framesPerExposure = framesPerExposure,
            groupsAboveBaseline = groupsAboveBaseline,
            onDone = onDone
        )
        controller = burst
        setInputsEnabled(false)
        statusView?.text = "Burst: starting..."
        burst.start()
        return true
    }

    internal fun onProgress(text: String) {
        statusView?.text = text
    }

    internal fun onFinished(activity: Activity, error: String?) {
        controller = null
        setInputsEnabled(true)
        statusView?.text = when {
            error != null -> "Burst failed: $error"
            else -> "Burst saved - noisy DNGs only"
        }
        val message = if (error != null) "Burst failed: $error" else "Burst saved"
        Toast.makeText(activity, message, if (error != null) Toast.LENGTH_LONG else Toast.LENGTH_SHORT)
            .show()
    }

    private fun syncFrames(prefs: SharedPreferences): Int {
        val value = BurstSettings.clampFramesPerExposure(
            framesInput?.text?.toString()?.toIntOrNull()
                ?: BurstSettings.DEFAULT_FRAMES_PER_EXPOSURE
        )
        framesInput?.setText(value.toString())
        prefs.edit().putInt(BurstSettings.PREF_FRAMES_PER_EXPOSURE, value).apply()
        return value
    }

    private fun syncGroups(prefs: SharedPreferences): Int {
        val value = BurstSettings.clampGroupsAboveBaseline(
            groupsInput?.text?.toString()?.toIntOrNull()
                ?: BurstSettings.DEFAULT_GROUPS_ABOVE_BASELINE
        )
        groupsInput?.setText(value.toString())
        prefs.edit().putInt(BurstSettings.PREF_GROUPS_ABOVE_BASELINE, value).apply()
        return value
    }

    private fun setInputsEnabled(enabled: Boolean) {
        checkbox?.isEnabled = enabled
        framesInput?.isEnabled = enabled
        groupsInput?.isEnabled = enabled
    }
}
