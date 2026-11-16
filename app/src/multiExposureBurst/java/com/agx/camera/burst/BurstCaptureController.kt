package com.agx.camera.burst

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.os.Handler
import android.os.StatFs
import android.os.SystemClock
import com.agx.camera.CrashLogger
import com.agx.camera.MainActivity
import com.agx.camera.camera.AutofocusController
import com.agx.camera.camera.Camera2Manager
import com.agx.camera.camera.LensManager
import com.agx.camera.camera.ShutterController
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.log2
import kotlin.math.min

/**
 * One worker-thread burst that saves noisy RAW DNGs only.
 *
 * The camera remains on its continuous RAW preview request. Frames are pulled
 * with Camera2Manager.grabRawFrameWithResult(), written with their own
 * TotalCaptureResult, and closed before the next frame. There is no on-device
 * merge, clean DNG, temporary sidecar, or zip.
 *
 * A burst always captures the baseline exposure group and the configured
 * number of higher-exposure groups. Group 0 is baseline; group n is requested
 * at baseline * 2^(3*n), capped at the sensor's maximum exposure. The actual
 * ISO and exposure of every frame are carried by its DNG metadata.
 */
internal class BurstCaptureController(
    private val activity: MainActivity,
    private val camera2Manager: Camera2Manager,
    private val lensManager: LensManager,
    private val session: MainActivity.CaptureSession,
    private val shutterController: ShutterController,
    private val autofocusController: AutofocusController,
    private val mainHandler: Handler,
    private val isManualMode: Boolean,
    private val restoreAutoExposure: () -> Unit,
    private val restoreManualExposure: (Int, Long) -> Unit,
    private val framesPerExposure: Int,
    private val groupsAboveBaseline: Int,
    private val onDone: () -> Unit
) {
    private data class CapturedFrame(
        val image: Image,
        val result: TotalCaptureResult
    )

    private val worker = Thread({ runBurst() }, "AgXMultiExposureBurst")

    fun start() {
        worker.start()
    }

    private fun runBurst() {
        var error: String? = null
        var exposureChanged = false
        var awbLockedByUs = false
        var manualFocusUsed = false
        var priorIso = 0
        var priorNs = 0L

        val shotId = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date())
        val relativePath = "DCIM/AgXCamBurst/$shotId/"
        val frames = BurstSettings.clampFramesPerExposure(framesPerExposure)
        val groups = BurstSettings.clampGroupsAboveBaseline(groupsAboveBaseline)

        try {
            val lens = lensManager.activeLens
                ?: throw IllegalStateException("no active lens")
            val chars = lensManager.getCharacteristicsForLens(lens)
                ?: throw IllegalStateException("no camera characteristics")
            val rawSize = camera2Manager.rawSize
            if (rawSize.width <= 0 || rawSize.height <= 0) {
                throw IllegalStateException("RAW stream is not active")
            }

            val (baseIso, baseNs) = camera2Manager.lastExposureForExif()
            if (baseIso <= 0 || baseNs <= 0L) {
                throw IllegalStateException("baseline exposure is not available")
            }
            priorIso = baseIso
            priorNs = baseNs
            val maxExposureNs = chars
                .get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
                ?.upper ?: Long.MAX_VALUE
            val groupExposures = LongArray(groups + 1) { index ->
                if (index == 0) {
                    baseNs
                } else {
                    min(
                        BurstSettings.requestedExposureNs(baseNs, index),
                        maxExposureNs
                    )
                }
            }
            if (groupExposures[1] <= baseNs) {
                throw IllegalStateException(
                    "cannot raise exposure: baseline ${baseNs}ns is already at the sensor limit " +
                        "${maxExposureNs}ns"
                )
            }
            checkFreeSpace(rawSize.width, rawSize.height, frames * (groups + 1))

            val activeArray = lensManager.getSensorActiveArraySize(lens)
            if (camera2Manager.isAwbLocked) {
                // Leave the user's lock in place.
            } else {
                camera2Manager.lockAwb()
                awbLockedByUs = true
            }

            if (!camera2Manager.isManualFocus && !autofocusController.isLocked) {
                manualFocusUsed = freezeFocus(activeArray, session.isFrontCamera)
            }

            val exifOrientation = exifOrientation(session)
            val total = groupExposures.size
            for (groupIndex in groupExposures.indices) {
                val exposureNs = groupExposures[groupIndex]
                val groupName = BurstSettings.groupName(groupIndex)
                val actualEv = if (groupIndex == 0) {
                    0.0
                } else {
                    log2(exposureNs.toDouble() / baseNs.toDouble())
                }
                if (groupIndex > 0) {
                    progress(
                        "Burst: $groupName ${formatNs(exposureNs)} " +
                            "(${String.format(Locale.US, "%.1f", actualEv)} stops, " +
                            "${groupIndex + 1}/$total)"
                    )
                } else {
                    progress("Burst: baseline ${baseIso} ISO / ${formatNs(baseNs)}")
                }

                exposureChanged = true
                camera2Manager.setManualExposure(baseIso, exposureNs)
                waitForExposure(baseIso, exposureNs)
                drainFrames(BurstSettings.SETTLE_FRAMES)

                for (index in 0 until frames) {
                    val frame = captureFrame(groupName, index, baseIso, exposureNs)
                    try {
                        writeFrame(
                            relativePath,
                            groupName,
                            index,
                            frame,
                            chars,
                            exifOrientation
                        )
                    } finally {
                        frame.image.close()
                    }
                    progress("Burst: $groupName ${index + 1}/$frames")
                }
            }
        } catch (t: Throwable) {
            error = t.message ?: t.javaClass.simpleName
            CrashLogger.log(TAG, "burst failed: $error")
        } finally {
            if (exposureChanged) {
                try {
                    if (isManualMode && priorIso > 0 && priorNs > 0L) {
                        restoreManualExposure(priorIso, priorNs)
                    } else {
                        restoreAutoExposure()
                    }
                } catch (t: Throwable) {
                    CrashLogger.log(TAG, "exposure restore failed: ${t.message}")
                }
            }
            if (awbLockedByUs) {
                try {
                    camera2Manager.unlockAwb()
                } catch (t: Throwable) {
                    CrashLogger.log(TAG, "AWB restore failed: ${t.message}")
                }
            }
            if (manualFocusUsed) {
                try {
                    camera2Manager.resetAutoFocus()
                } catch (t: Throwable) {
                    CrashLogger.log(TAG, "focus restore failed: ${t.message}")
                }
            }

            val finalError = error
            mainHandler.post {
                if (finalError == null) {
                    shutterController.onCaptureComplete()
                } else {
                    shutterController.onCaptureFailed()
                }
                BurstFeature.onFinished(activity, finalError)
                onDone()
            }
        }
    }

    private fun captureFrame(
        group: String,
        index: Int,
        iso: Int,
        exposureNs: Long
    ): CapturedFrame {
        var lastProblem = "no frame"
        for (attempt in 0 until 6) {
            val pair = camera2Manager.grabRawFrameWithResult(
                BurstSettings.FRAME_TIMEOUT_MS
            )
            if (pair == null) {
                lastProblem = "timed out"
                continue
            }
            val image = pair.first
            val result = pair.second
            if (!matches(result, iso, exposureNs)) {
                image.close()
                lastProblem = "exposure not settled"
                continue
            }
            return CapturedFrame(image, result)
        }
        throw IllegalStateException("$group frame $index: $lastProblem")
    }

    private fun writeFrame(
        relativePath: String,
        group: String,
        index: Int,
        frame: CapturedFrame,
        chars: CameraCharacteristics,
        exifOrientation: Int
    ) {
        val fileName = String.format(Locale.US, "%s_%02d.dng", group, index)
        BurstDngWriter.writeNoisyFrame(
            context = activity,
            relativePath = relativePath,
            fileName = fileName,
            image = frame.image,
            chars = chars,
            result = frame.result,
            exifOrientation = exifOrientation
        )
    }

    private fun waitForExposure(iso: Int, exposureNs: Long) {
        val deadline = SystemClock.elapsedRealtime() +
            BurstSettings.EXPOSURE_SETTLE_TIMEOUT_MS
        while (SystemClock.elapsedRealtime() < deadline) {
            val result = camera2Manager.lastCaptureResult()
            if (result != null && matches(result, iso, exposureNs)) return
            Thread.sleep(20)
        }
        throw IllegalStateException(
            "exposure did not settle at ${iso} ISO / ${formatNs(exposureNs)}"
        )
    }

    private fun matches(result: TotalCaptureResult, iso: Int, exposureNs: Long): Boolean {
        val resultIso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: return false
        val resultNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: return false
        val tolerance = maxOf(
            BurstSettings.EXPOSURE_TOLERANCE_NS,
            (exposureNs * BurstSettings.EXPOSURE_TOLERANCE_FRACTION).toLong()
        )
        val isoTolerance = maxOf(1, (iso * 0.02f).toInt())
        return abs(resultIso - iso) <= isoTolerance &&
            abs(resultNs - exposureNs) <= tolerance
    }

    private fun drainFrames(count: Int) {
        for (i in 0 until count) {
            camera2Manager.grabRawFrame(BurstSettings.FRAME_TIMEOUT_MS)?.close()
        }
    }

    private fun freezeFocus(activeArray: android.graphics.Rect, isFrontCamera: Boolean): Boolean {
        val lastDistance = camera2Manager.lastAutoFocusDistanceDiopters
        if (lastDistance != null) {
            camera2Manager.setManualFocus(lastDistance)
            return true
        }
        autofocusController.setFocusPoint(
            0.5f,
            0.5f,
            activeArray,
            isFrontCamera,
            triggerScan = true
        )
        val deadline = SystemClock.elapsedRealtime() + 2_500L
        while (SystemClock.elapsedRealtime() < deadline) {
            val distance = camera2Manager.lastAutoFocusDistanceDiopters
            if (distance != null) {
                camera2Manager.setManualFocus(distance)
                return true
            }
            Thread.sleep(50)
        }
        return false
    }

    private fun exifOrientation(session: MainActivity.CaptureSession): Int {
        val rotation = if (session.isFrontCamera) {
            (session.sensorOrientation - session.deviceOrientation + 360) % 360
        } else {
            (session.sensorOrientation + session.deviceOrientation) % 360
        }
        return when (rotation) {
            90 -> 6
            180 -> 3
            270 -> 8
            else -> 1
        }
    }

    private fun checkFreeSpace(width: Int, height: Int, frameCount: Int) {
        val root = activity.getExternalFilesDir(null) ?: activity.filesDir
        val available = try {
            StatFs(root.absolutePath).availableBytes
        } catch (t: Throwable) {
            Long.MAX_VALUE
        }
        val frameBytes = width.toLong() * height.toLong() * 2L
        // DNG conversion plus the public copy, with headroom for MediaStore.
        val required = frameBytes * frameCount * 2L + 256L * 1024L * 1024L
        if (available < required) {
            throw IllegalStateException(
                "not enough free space: need ${formatBytes(required)}, have ${formatBytes(available)}"
            )
        }
    }

    private fun formatNs(ns: Long): String =
        if (ns >= 1_000_000L) {
            String.format(Locale.US, "%.3f ms", ns / 1_000_000.0)
        } else {
            "${ns} ns"
        }

    private fun formatBytes(bytes: Long): String =
        String.format(Locale.US, "%.1f GB", bytes / (1024.0 * 1024.0 * 1024.0))

    private fun progress(text: String) {
        CrashLogger.log(TAG, text)
        mainHandler.post { BurstFeature.onProgress(text) }
    }

    companion object {
        private const val TAG = "BurstCapture"
    }
}
