package com.oralc.detector

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import com.oralc.detector.core.Decision
import com.oralc.detector.core.Img
import com.oralc.detector.core.Quality
import com.oralc.detector.core.QualityLimits
import com.oralc.detector.core.Resample
import com.oralc.detector.core.Rule
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.nio.FloatBuffer

/**
 * On-device version of app/predictor.py. Everything after the 224x224 model
 * input (normalisation, DINOv2, scaler, feature selection, One-Class SVM) is
 * inside oral_model.onnx; this class prepares the input and applies the rule.
 */
class OralClassifier(context: Context) {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val accept: Double
    private val reject: Double
    private val limits: QualityLimits
    private val short: Int
    private val size: Int
    private val jpegQuality: Int

    init {
        val cfg = JSONObject(context.assets.open("oral_config.json").bufferedReader().readText())
        accept = cfg.getDouble("accept_threshold")
        reject = cfg.getDouble("reject_threshold")
        val q = cfg.getJSONObject("quality")
        limits = QualityLimits(q.getDouble("min_brightness"), q.getDouble("max_noise"), q.getDouble("min_sharpness"))
        short = cfg.getInt("resize_short")
        size = cfg.getInt("size")
        jpegQuality = cfg.getInt("jpeg_quality")
        val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
        session = env.createSession(context.assets.open("oral_model.onnx").readBytes(), opts)
    }

    class Result(val decision: Decision, val modelInput: Bitmap, val millis: Long)

    fun classify(context: Context, uri: Uri): Result {
        val t0 = System.currentTimeMillis()
        val photo = loadUpright(context, uri)
        val im = prepare(photo)
        val q = Quality.measure(im)
        val score = score(im)
        val d = Rule.decide(score, q, limits, accept, reject)
        return Result(d, Bitmap.createBitmap(im.px, im.width, im.height, Bitmap.Config.ARGB_8888),
            System.currentTimeMillis() - t0)
    }

    /** Shorter side 256 (Pillow bicubic), centre crop 224, JPEG q90 round trip: the training recipe. */
    private fun prepare(photo: Bitmap): Img {
        val px = IntArray(photo.width * photo.height)
        photo.getPixels(px, 0, photo.width, 0, 0, photo.width, photo.height)
        val crop = Resample.shorterSideCenterCrop(Img(photo.width, photo.height, px), short, size)
        val bmp = Bitmap.createBitmap(crop.px, size, size, Bitmap.Config.ARGB_8888)
        val bytes = ByteArrayOutputStream().also { bmp.compress(Bitmap.CompressFormat.JPEG, jpegQuality, it) }.toByteArray()
        val back = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        val out = IntArray(size * size)
        back.getPixels(out, 0, size, 0, 0, size, size)
        return Img(size, size, out)
    }

    private fun score(im: Img): Double {
        val buf = FloatBuffer.allocate(size * size * 3)
        for (p in im.px) {
            buf.put(((p shr 16) and 0xFF).toFloat())
            buf.put(((p shr 8) and 0xFF).toFloat())
            buf.put((p and 0xFF).toFloat())
        }
        buf.rewind()
        OnnxTensor.createTensor(env, buf, longArrayOf(1, size.toLong(), size.toLong(), 3)).use { t ->
            session.run(mapOf("pixels" to t)).use { r ->
                return (r[0].value as FloatArray)[0].toDouble()
            }
        }
    }

    /**
     * Decodes the photo the right way up. Very large photos are decoded at a
     * reduced size (shorter side still at least 1024 px, four times the 256 px
     * the model uses), which keeps memory low and barely changes the input.
     */
    private fun loadUpright(context: Context, uri: Uri): Bitmap {
        val cr = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        cr.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (minOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= 1024) sample *= 2
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val bmp = cr.openInputStream(uri).use { BitmapFactory.decodeStream(it, null, opts) }
            ?: throw IllegalArgumentException("That file isn't a readable image.")
        val orientation = cr.openInputStream(uri).use {
            it?.let { s -> ExifInterface(s).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL) }
        } ?: ExifInterface.ORIENTATION_NORMAL
        val m = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
            ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(270f); m.postScale(-1f, 1f) }
            else -> return bmp
        }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }
}
