package com.oralc.detector

import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.view.View
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.core.content.FileProvider
import com.oralc.detector.core.Verdict
import java.io.File
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private var classifier: OralClassifier? = null
    private var cameraUri: Uri? = null

    private lateinit var status: TextView
    private lateinit var verdict: TextView
    private lateinit var reason: TextView
    private lateinit var photo: ImageView
    private lateinit var modelInput: ImageView
    private lateinit var details: TextView
    private lateinit var gallery: Button
    private lateinit var camera: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        status = findViewById(R.id.status)
        verdict = findViewById(R.id.verdict)
        reason = findViewById(R.id.reason)
        photo = findViewById(R.id.photo)
        modelInput = findViewById(R.id.model_input)
        details = findViewById(R.id.details)
        gallery = findViewById(R.id.btn_gallery)
        camera = findViewById(R.id.btn_camera)

        gallery.setOnClickListener {
            startActivityForResult(Intent(Intent.ACTION_GET_CONTENT).setType("image/*"), REQ_GALLERY)
        }
        camera.setOnClickListener { openCamera() }
        setBusy(true, getString(R.string.loading_model))

        worker.execute {
            val c = runCatching { OralClassifier(this) }
            runOnUiThread {
                c.onSuccess { classifier = it; setBusy(false, getString(R.string.ready)) }
                    .onFailure { setBusy(true, "Could not load the model: ${it.message}") }
            }
        }
        // Shared to the app, or opened with it from a gallery / file manager.
        intent?.let { i ->
            @Suppress("DEPRECATION")
            val uri = when (i.action) {
                Intent.ACTION_SEND -> i.getParcelableExtra<Uri>(Intent.EXTRA_STREAM) ?: i.data
                Intent.ACTION_VIEW -> i.data
                else -> null
            }
            pending = uri
        }
    }

    private var pending: Uri? = null

    private fun openCamera() {
        val dir = File(cacheDir, "images").apply { mkdirs() }
        val file = File(dir, "capture_${System.currentTimeMillis()}.jpg")
        val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
        cameraUri = uri
        val i = Intent(MediaStore.ACTION_IMAGE_CAPTURE)
            .putExtra(MediaStore.EXTRA_OUTPUT, uri)
            .addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION)
        runCatching { startActivityForResult(i, REQ_CAMERA) }
            .onFailure { status.text = getString(R.string.no_camera) }
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        val uri = when (requestCode) {
            REQ_GALLERY -> data?.data
            REQ_CAMERA -> cameraUri
            else -> null
        } ?: return
        classify(uri)
    }

    private fun classify(uri: Uri) {
        val c = classifier ?: run { pending = uri; return }
        setBusy(true, getString(R.string.classifying))
        // A photo the app may not read must give an error message, not a crash.
        runCatching { photo.setImageURI(uri) }.onFailure { photo.setImageDrawable(null) }
        worker.execute {
            val r = runCatching { c.classify(this, uri) }
            runOnUiThread {
                setBusy(false, "")
                r.onSuccess { show(it) }.onFailure {
                    verdict.visibility = View.GONE
                    status.text = "Error: ${it.message}"
                }
            }
        }
    }

    private fun show(r: OralClassifier.Result) {
        val d = r.decision
        val (text, fg, bg) = when (d.verdict) {
            Verdict.ORAL -> Triple("✓  Oral image", "#1F8A4C", "#E7F5EC")
            Verdict.NOT_ORAL -> Triple("✗  Not an oral image", "#B93A32", "#FBECEB")
            Verdict.RETAKE -> Triple("↻  Please retake the photo", "#8A5A00", "#FFF6E0")
        }
        verdict.text = text
        verdict.setTextColor(Color.parseColor(fg))
        verdict.background = GradientDrawable().apply { setColor(Color.parseColor(bg)); cornerRadius = 24f }
        verdict.visibility = View.VISIBLE
        reason.text = d.reason
        reason.visibility = if (d.reason.isEmpty()) View.GONE else View.VISIBLE
        modelInput.setImageBitmap(r.modelInput)
        val q = d.quality
        details.text = "Score %.2f · brightness %.2f · noise %.3f · sharpness %.1f · %d ms".format(
            d.score, q.brightness, q.noise, q.sharpness, r.millis)
    }

    private fun setBusy(busy: Boolean, msg: String) {
        gallery.isEnabled = !busy
        camera.isEnabled = !busy
        status.text = msg
        status.visibility = if (msg.isEmpty()) View.GONE else View.VISIBLE
        if (!busy) pending?.let { pending = null; classify(it) }
    }

    override fun onDestroy() {
        worker.shutdown()
        super.onDestroy()
    }

    companion object {
        private const val REQ_GALLERY = 1
        private const val REQ_CAMERA = 2
    }
}
