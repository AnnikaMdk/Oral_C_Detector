package com.oralc.detector

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import com.oralc.detector.core.Img
import com.oralc.detector.core.Quality
import com.oralc.detector.core.QualityLimits
import com.oralc.detector.core.Resample
import com.oralc.detector.core.Rule
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.awt.image.BufferedImage
import java.io.File
import java.nio.FloatBuffer
import javax.imageio.ImageIO
import kotlin.math.abs

/**
 * Checks, on this PC, that the app's Kotlin code does what the Python app does.
 * Reference cases come from mobile/tools/make_parity_cases.py (dataset images,
 * so they live outside the repository); the test is skipped without them.
 *
 *   gradlew :app:testDebugUnitTest --tests com.oralc.detector.ParityTest -i
 */
class ParityTest {
    private val casesFile = File(System.getenv("ORAL_PARITY") ?: "E:/IISC/Progress/v2_work/mobile_parity/cases.tsv")
    private val assets = File("src/main/assets")

    private fun read(f: String): Img {
        val b = ImageIO.read(File(f)) ?: error("cannot read $f")
        val rgb = if (b.type == BufferedImage.TYPE_INT_RGB) b else
            BufferedImage(b.width, b.height, BufferedImage.TYPE_INT_RGB).also { it.graphics.drawImage(b, 0, 0, null) }
        return Img(rgb.width, rgb.height, rgb.getRGB(0, 0, rgb.width, rgb.height, null, 0, rgb.width))
    }

    @Test
    fun matchesPython() {
        assumeTrue("parity cases not found: $casesFile", casesFile.exists())
        val cfg = JSONObject(File(assets, "oral_config.json").readText())
        val accept = cfg.getDouble("accept_threshold")
        val reject = cfg.getDouble("reject_threshold")
        val q = cfg.getJSONObject("quality")
        val lim = QualityLimits(q.getDouble("min_brightness"), q.getDouble("max_noise"), q.getDouble("min_sharpness"))

        val env = OrtEnvironment.getEnvironment()
        val session = env.createSession(File(assets, "oral_model.onnx").readBytes())

        val lines = casesFile.readLines()
        val head = lines[0].split("\t")
        fun col(r: List<String>, name: String) = r[head.indexOf(name)]

        var n = 0
        var cropDiffSum = 0.0
        var cropMaxDiff = 0
        var sameDecision = 0
        var maxScoreDiff = 0.0
        var maxRelQ = 0.0
        for (line in lines.drop(1)) {
            val r = line.split("\t")
            // 1. Resize + centre crop vs Pillow (different JPEG decoders add +-1 or 2 levels).
            val crop = Resample.shorterSideCenterCrop(read(col(r, "original")), 256, 224)
            val ref = read(col(r, "crop_png"))
            var d = 0L
            for (i in crop.px.indices) for (c in 0 until 3) {
                val e = abs(crop.channel(i, c) - ref.channel(i, c))
                d += e
                if (e > cropMaxDiff) cropMaxDiff = e
            }
            cropDiffSum += d.toDouble() / (crop.px.size * 3)

            // 2. Quality measures and 3. ONNX score, both on the pipeline's model input.
            val enc = read(col(r, "encoded"))
            val qm = Quality.measure(enc)
            for ((mine, theirs) in listOf(qm.brightness to col(r, "brightness"), qm.noise to col(r, "noise"),
                                          qm.sharpness to col(r, "sharpness"))) {
                val t = theirs.toDouble()
                maxRelQ = maxOf(maxRelQ, abs(mine - t) / maxOf(abs(t), 1e-6))
            }
            val buf = FloatBuffer.allocate(224 * 224 * 3)
            for (p in enc.px) { buf.put(((p shr 16) and 0xFF).toFloat()); buf.put(((p shr 8) and 0xFF).toFloat()); buf.put((p and 0xFF).toFloat()) }
            buf.rewind()
            val score = OnnxTensor.createTensor(env, buf, longArrayOf(1, 224, 224, 3)).use { t ->
                session.run(mapOf("pixels" to t)).use { (it[0].value as FloatArray)[0].toDouble() }
            }
            val refScore = col(r, "ref_score").toDouble()
            maxScoreDiff = maxOf(maxScoreDiff, abs(score - refScore))

            val pyQ = com.oralc.detector.core.QualityMeasures(col(r, "brightness").toDouble(),
                col(r, "noise").toDouble(), col(r, "sharpness").toDouble())
            val mine = Rule.decide(score, qm, lim, accept, reject).verdict
            val theirs = Rule.decide(refScore, pyQ, lim, accept, reject).verdict
            if (mine == theirs) sameDecision++
            n++
        }
        val meanCrop = cropDiffSum / n
        println("parity over $n images:")
        println("  resize+crop vs Pillow: mean |diff| %.3f levels, max %d".format(meanCrop, cropMaxDiff))
        println("  quality measures: max relative diff %.4f".format(maxRelQ))
        println("  ONNX score vs Python: max |diff| %.4f".format(maxScoreDiff))
        println("  same decision: $sameDecision / $n")
        assertTrue("resize differs from Pillow", meanCrop < 1.0)
        assertTrue("decisions differ", sameDecision >= n * 0.99)
    }
}
