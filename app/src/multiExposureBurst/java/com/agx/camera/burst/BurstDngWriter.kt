package com.agx.camera.burst

import android.content.ContentValues
import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.DngCreator
import android.hardware.camera2.TotalCaptureResult
import android.media.Image
import android.net.Uri
import android.provider.MediaStore
import com.agx.camera.CrashLogger

/**
 * Writes noisy burst DNGs directly into a per-shot MediaStore folder.
 *
 * Each file uses the platform DngCreator with that frame's own result, so it
 * carries the real ISO and exposure. No clean/merged DNG is produced.
 */
internal object BurstDngWriter {
    private const val TAG = "BurstDngWriter"

    fun writeNoisyFrame(
        context: Context,
        relativePath: String,
        fileName: String,
        image: Image,
        chars: CameraCharacteristics,
        result: TotalCaptureResult,
        exifOrientation: Int
    ): Uri {
        val uri = insertPending(
            context,
            relativePath,
            fileName,
            dateTakenMs = System.currentTimeMillis()
        )
        try {
            context.contentResolver.openOutputStream(uri)?.use { out ->
                DngCreator(chars, result).use { creator ->
                    creator.setOrientation(exifOrientation)
                    creator.writeImage(out, image)
                }
            } ?: throw IllegalStateException("cannot open $fileName")
            clearPending(context, uri)
            CrashLogger.log(TAG, "burst frame saved file=$fileName uri=$uri")
            return uri
        } catch (t: Throwable) {
            context.contentResolver.delete(uri, null, null)
            throw t
        }
    }

    private fun insertPending(
        context: Context,
        relativePath: String,
        fileName: String,
        dateTakenMs: Long
    ): Uri {
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, fileName)
            put(MediaStore.MediaColumns.MIME_TYPE, "image/x-adobe-dng")
            put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
            put(MediaStore.MediaColumns.DATE_TAKEN, dateTakenMs)
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        return context.contentResolver.insert(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            values
        ) ?: throw IllegalStateException("MediaStore insert failed for $fileName")
    }

    private fun clearPending(context: Context, uri: Uri) {
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.IS_PENDING, 0)
        }
        context.contentResolver.update(uri, values, null, null)
    }
}
