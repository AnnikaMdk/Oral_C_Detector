package com.oralc.detector.core

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/**
 * An 8-bit image, one Int per pixel packed as 0xAARRGGBB (the same layout as
 * android.graphics.Bitmap.getPixels), or single-channel grey in the low byte.
 */
class Img(val width: Int, val height: Int, val px: IntArray, val grey: Boolean = false) {
    fun channel(i: Int, c: Int): Int = if (grey) px[i] and 0xFF else (px[i] shr (16 - 8 * c)) and 0xFF
}

/**
 * Port of Pillow's resampling (libImaging/Resample.c), so the phone produces
 * the same 224x224 input the model was trained on: separable convolution,
 * horizontal pass then vertical, support widened by the scale when shrinking
 * (antialiasing), coefficients in 22-bit fixed point, each pass rounded to 8 bits.
 */
object Resample {
    private const val PRECISION_BITS = 32 - 8 - 2

    private fun bicubic(x0: Double): Double {
        val a = -0.5
        val x = abs(x0)
        return when {
            x < 1.0 -> ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            x < 2.0 -> (((x - 5.0) * x + 8.0) * x - 4.0) * a
            else -> 0.0
        }
    }

    private fun bilinear(x0: Double): Double {
        val x = abs(x0)
        return if (x < 1.0) 1.0 - x else 0.0
    }

    private class Coeffs(val bounds: IntArray, val k: IntArray, val ksize: Int)

    private fun coeffs(inSize: Int, outSize: Int, filter: (Double) -> Double, support0: Double): Coeffs {
        val scale = inSize.toDouble() / outSize
        val filterscale = max(scale, 1.0)
        val support = support0 * filterscale
        val ksize = ceil(support).toInt() * 2 + 1
        val kd = DoubleArray(outSize * ksize)
        val bounds = IntArray(outSize * 2)
        for (xx in 0 until outSize) {
            val center = (xx + 0.5) * scale
            val ss = 1.0 / filterscale
            // C casts truncate toward zero; Pillow relies on that here.
            var xmin = (center - support + 0.5).toInt()
            if (xmin < 0) xmin = 0
            var xmax = (center + support + 0.5).toInt()
            if (xmax > inSize) xmax = inSize
            xmax -= xmin
            var ww = 0.0
            for (x in 0 until xmax) {
                val w = filter((x + xmin - center + 0.5) * ss)
                kd[xx * ksize + x] = w
                ww += w
            }
            for (x in 0 until xmax) if (ww != 0.0) kd[xx * ksize + x] /= ww
            bounds[xx * 2] = xmin
            bounds[xx * 2 + 1] = xmax
        }
        val k = IntArray(kd.size) { i ->
            val v = kd[i] * (1 shl PRECISION_BITS)
            (if (v < 0) v - 0.5 else v + 0.5).toInt()
        }
        return Coeffs(bounds, k, ksize)
    }

    private fun clip8(v: Long): Int {
        val s = (v shr PRECISION_BITS).toInt()
        return if (s < 0) 0 else if (s > 255) 255 else s
    }

    private fun pass(src: Img, outW: Int, outH: Int, c: Coeffs, horizontal: Boolean): Img {
        val nch = if (src.grey) 1 else 3
        val out = IntArray(outW * outH)
        val init = 1L shl (PRECISION_BITS - 1)
        for (y in 0 until outH) for (x in 0 until outW) {
            val o = if (horizontal) x else y
            val lo = c.bounds[o * 2]
            val n = c.bounds[o * 2 + 1]
            val acc = LongArray(nch) { init }
            for (t in 0 until n) {
                val w = c.k[o * c.ksize + t].toLong()
                val i = if (horizontal) y * src.width + lo + t else (lo + t) * src.width + x
                for (ch in 0 until nch) acc[ch] += src.channel(i, ch) * w
            }
            out[y * outW + x] = if (src.grey) clip8(acc[0])
            else (0xFF shl 24) or (clip8(acc[0]) shl 16) or (clip8(acc[1]) shl 8) or clip8(acc[2])
        }
        return Img(outW, outH, out, src.grey)
    }

    private fun resize(src: Img, w: Int, h: Int, filter: (Double) -> Double, support: Double): Img {
        var im = src
        if (w != im.width) im = pass(im, w, im.height, coeffs(im.width, w, filter, support), horizontal = true)
        if (h != im.height) im = pass(im, im.width, h, coeffs(im.height, h, filter, support), horizontal = false)
        return im
    }

    fun bicubic(src: Img, w: Int, h: Int) = resize(src, w, h, ::bicubic, 2.0)
    fun bilinear(src: Img, w: Int, h: Int) = resize(src, w, h, ::bilinear, 1.0)

    /** Same as run_pipeline.shorter_side_center_crop: shorter side to `short`, centre crop `size`. */
    fun shorterSideCenterCrop(src: Img, short: Int, size: Int): Img {
        val scale = short.toDouble() / min(src.width, src.height)
        val nw = max(size, Math.rint(src.width * scale).toInt())   // Python round(): halves to even
        val nh = max(size, Math.rint(src.height * scale).toInt())
        val r = bicubic(src, nw, nh)
        val left = (nw - size) / 2
        val top = (nh - size) / 2
        val out = IntArray(size * size)
        for (y in 0 until size) System.arraycopy(r.px, (y + top) * nw + left, out, y * size, size)
        return Img(size, size, out)
    }

    /** Pillow's RGB -> L conversion (ITU-R 601-2 luma, 16-bit fixed point). */
    fun toGrey(src: Img): Img = Img(src.width, src.height, IntArray(src.px.size) { i ->
        val p = src.px[i]
        (((p shr 16) and 0xFF) * 19595 + ((p shr 8) and 0xFF) * 38470 + (p and 0xFF) * 7471 + 0x8000) shr 16
    }, grey = true)
}
