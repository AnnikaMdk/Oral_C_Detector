package com.oralc.detector.core

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.sqrt

/** Port of app/quality.py. Measured on the 224x224 model input. */
data class QualityMeasures(val brightness: Double, val noise: Double, val sharpness: Double)

data class QualityLimits(val minBrightness: Double, val maxNoise: Double, val minSharpness: Double)

enum class QualityIssue(val message: String) {
    TOO_DARK("The photo is too dark. Use more light (turn on the flash or face a window) and retake it."),
    TOO_NOISY("The photo is grainy, usually from low light. Add light and retake it."),
    TOO_BLURRY("The photo is blurry. Hold the phone steady, tap to focus on the mouth and retake it."),
}

object Quality {
    fun measure(im224: Img): QualityMeasures {
        val grey = Resample.toGrey(im224)
        val w = grey.width
        val h = grey.height
        val g = DoubleArray(w * h) { (grey.px[it] and 0xFF) / 255.0 }

        // 95th-percentile luminance, numpy's default linear interpolation.
        val sorted = g.sortedArray()
        val pos = 0.95 * (sorted.size - 1)
        val lo = floor(pos).toInt()
        val hi = minOf(lo + 1, sorted.size - 1)
        val brightness = sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo])

        // Immerkaer's noise estimate: |I * [[1,-2,1],[-2,4,-2],[1,-2,1]]|.
        var sumAbs = 0.0
        var sum = 0.0
        for (v in g) sum += v
        for (y in 1 until h - 1) for (x in 1 until w - 1) {
            fun p(dy: Int, dx: Int) = g[(y + dy) * w + (x + dx)]
            val c = p(-1, -1) - 2 * p(-1, 0) + p(-1, 1) - 2 * p(0, -1) + 4 * p(0, 0) -
                2 * p(0, 1) + p(1, -1) - 2 * p(1, 0) + p(1, 1)
            sumAbs += abs(c)
        }
        val sigma = sqrt(PI / 2) * sumAbs / (6.0 * (w - 2) * (h - 2))
        val noise = sigma / max(sum / g.size, 1e-3)

        // Laplacian variance of a half-size copy, over its mean squared.
        val small = Resample.bilinear(grey, w / 2, h / 2)
        val sw = small.width
        val sh = small.height
        val s = DoubleArray(sw * sh) { (small.px[it] and 0xFF) / 255.0 }
        val lap = ArrayList<Double>((sw - 2) * (sh - 2))
        for (y in 1 until sh - 1) for (x in 1 until sw - 1) {
            val i = y * sw + x
            lap.add(-4 * s[i] + s[i - sw] + s[i + sw] + s[i - 1] + s[i + 1])
        }
        val lm = lap.average()
        val lvar = lap.sumOf { (it - lm) * (it - lm) } / lap.size
        val smean = s.average()
        val sharpness = lvar / (max(smean, 1e-3) * max(smean, 1e-3)) * 1e3

        return QualityMeasures(brightness, noise, sharpness)
    }

    fun issues(q: QualityMeasures, lim: QualityLimits): List<QualityIssue> = buildList {
        if (q.brightness < lim.minBrightness) add(QualityIssue.TOO_DARK)
        if (q.noise > lim.maxNoise) add(QualityIssue.TOO_NOISY)
        if (q.sharpness < lim.minSharpness) add(QualityIssue.TOO_BLURRY)
    }
}

enum class Verdict { ORAL, RETAKE, NOT_ORAL }

data class Decision(val verdict: Verdict, val reason: String, val score: Double,
                    val issues: List<QualityIssue>, val quality: QualityMeasures)

/** Port of the decision rule in app/predictor.py. */
object Rule {
    const val UNSURE = "The model is unsure about this photo. Retake it with the mouth open, " +
        "centred and filling most of the frame."

    fun decide(score: Double, q: QualityMeasures, lim: QualityLimits, accept: Double, reject: Double): Decision {
        val issues = Quality.issues(q, lim)
        return when {
            issues.isNotEmpty() -> Decision(Verdict.RETAKE, issues.joinToString(" ") { it.message }, score, issues, q)
            score > accept -> Decision(Verdict.ORAL, "", score, issues, q)
            score > reject -> Decision(Verdict.RETAKE, UNSURE, score, issues, q)
            else -> Decision(Verdict.NOT_ORAL, "", score, issues, q)
        }
    }
}
