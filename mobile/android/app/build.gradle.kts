plugins {
    id("com.android.application")
}

android {
    namespace = "com.oralc.detector"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.oralc.detector"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        // Real phones only (ARM); drops the x86 copies of ONNX Runtime from the APK.
        // (-Pemulator adds x86_64 so the same build runs on the PC emulator.)
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
            if (project.hasProperty("emulator")) abiFilters += "x86_64"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // The model is stored uncompressed so it can be read straight from the APK.
    androidResources {
        noCompress += "onnx"
    }
    testOptions {
        unitTests.all { it.maxHeapSize = "3g" }
    }
}

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.30.0")
    implementation("androidx.core:core:1.17.0")
    implementation("androidx.exifinterface:exifinterface:1.4.1")

    // PC-side parity test: the same Kotlin image code + ONNX Runtime for the JVM.
    testImplementation("junit:junit:4.13.2")
    // 1.18: newer Windows JVM builds crash against the MSVC runtime the JDK loads (msvcp140.dll).
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.18.0")
    testImplementation("org.json:json:20240303")
}
