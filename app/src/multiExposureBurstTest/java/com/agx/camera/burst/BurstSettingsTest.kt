package com.agx.camera.burst

import org.junit.Assert.assertEquals
import org.junit.Test

class BurstSettingsTest {
    @Test
    fun framesPerExposureIsClamped() {
        assertEquals(3, BurstSettings.clampFramesPerExposure(-1))
        assertEquals(3, BurstSettings.clampFramesPerExposure(0))
        assertEquals(3, BurstSettings.clampFramesPerExposure(3))
        assertEquals(100, BurstSettings.clampFramesPerExposure(100))
        assertEquals(100, BurstSettings.clampFramesPerExposure(101))
    }

    @Test
    fun groupsAboveBaselineIsClamped() {
        assertEquals(1, BurstSettings.clampGroupsAboveBaseline(-1))
        assertEquals(1, BurstSettings.clampGroupsAboveBaseline(0))
        assertEquals(1, BurstSettings.clampGroupsAboveBaseline(1))
        assertEquals(4, BurstSettings.clampGroupsAboveBaseline(4))
        assertEquals(4, BurstSettings.clampGroupsAboveBaseline(5))
    }

    @Test
    fun defaultGroupNamesMatchTheCurrentCapture() {
        assertEquals("normal", BurstSettings.groupName(0))
        assertEquals("high", BurstSettings.groupName(1))
        assertEquals("high2", BurstSettings.groupName(2))
        assertEquals("high4", BurstSettings.groupName(4))
    }

    @Test
    fun requestedExposureUsesThreeStopSteps() {
        assertEquals(8_000_000L, BurstSettings.requestedExposureNs(1_000_000L, 1))
        assertEquals(64_000_000L, BurstSettings.requestedExposureNs(1_000_000L, 2))
        assertEquals(1_000_000L, BurstSettings.requestedExposureNs(1_000_000L, 0))
    }
}
