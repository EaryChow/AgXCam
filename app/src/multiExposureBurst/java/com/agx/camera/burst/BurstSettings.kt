package com.agx.camera.burst

import android.content.SharedPreferences

/**
 * Temporary data-collection settings for the multi-exposure RAW burst.
 *
 * The burst saves noisy DNGs only. There is no on-device merge, clean DNG, or
 * zip. The two developer controls are frames per exposure group and the number
 * of higher-exposure groups above the baseline.
 */
object BurstSettings {
    const val PREF_ENABLED = "multi_exposure_burst_enabled"
    const val PREF_FRAMES_PER_EXPOSURE = "multi_exposure_burst_frames_per_exposure"
    const val PREF_GROUPS_ABOVE_BASELINE = "multi_exposure_burst_groups_above_baseline"

    /** Current behavior: 20 baseline and 20 higher-exposure frames. */
    const val DEFAULT_FRAMES_PER_EXPOSURE = 20
    const val DEFAULT_GROUPS_ABOVE_BASELINE = 1

    const val MIN_FRAMES_PER_EXPOSURE = 3
    const val MAX_FRAMES_PER_EXPOSURE = 100
    const val MIN_GROUPS_ABOVE_BASELINE = 1
    const val MAX_GROUPS_ABOVE_BASELINE = 4

    /**
     * First higher group is +3 EV. Group 2 is +6 EV, group 3 is +9 EV, and
     * group 4 is +12 EV, always relative to the baseline exposure.
     */
    const val HIGH_EV = 3.0

    /** Reject a frame if its result is not this close to the requested value. */
    const val EXPOSURE_TOLERANCE_FRACTION = 0.02
    const val EXPOSURE_TOLERANCE_NS = 2_000L

    /** Number of transition frames discarded after each exposure change. */
    const val SETTLE_FRAMES = 3

    /** Per-frame allocation/readback timeout. */
    const val FRAME_TIMEOUT_MS = 5_000L

    /** How long to wait for the result stream to report the requested exposure. */
    const val EXPOSURE_SETTLE_TIMEOUT_MS = 5_000L

    fun clampFramesPerExposure(value: Int): Int =
        value.coerceIn(MIN_FRAMES_PER_EXPOSURE, MAX_FRAMES_PER_EXPOSURE)

    fun clampGroupsAboveBaseline(value: Int): Int =
        value.coerceIn(MIN_GROUPS_ABOVE_BASELINE, MAX_GROUPS_ABOVE_BASELINE)

    fun framesPerExposure(prefs: SharedPreferences): Int =
        clampFramesPerExposure(
            prefs.getInt(PREF_FRAMES_PER_EXPOSURE, DEFAULT_FRAMES_PER_EXPOSURE)
        )

    fun groupsAboveBaseline(prefs: SharedPreferences): Int =
        clampGroupsAboveBaseline(
            prefs.getInt(PREF_GROUPS_ABOVE_BASELINE, DEFAULT_GROUPS_ABOVE_BASELINE)
        )

    /** Group 0 is baseline; group n is the n-th higher group. */
    fun groupName(groupIndex: Int): String = when (groupIndex) {
        0 -> "normal"
        1 -> "high"
        else -> "high$groupIndex"
    }

    /** Requested exposure for group n, before the sensor maximum is applied. */
    fun requestedExposureNs(baselineNs: Long, groupIndex: Int): Long {
        if (groupIndex <= 0) return baselineNs
        val factor = Math.pow(2.0, HIGH_EV * groupIndex)
        return (baselineNs.toDouble() * factor).toLong()
    }
}
