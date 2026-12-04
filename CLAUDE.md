# CLAUDE.md

Guidance for Claude Code when working in this repository. The root `README.md` holds only
the project title. `LiFind/RELEASE_NOTES.md` is the reference for what version 1.0.1 changed
and how it was built and verified. This file covers what you need to build, test and change
the code safely.

## What this is

LiFind is a native Android app (Kotlin, Camera2, View Binding) that finds the phone's position
from three LEDs. One YOLO TensorFlow Lite model finds the LEDs and names them `1000`, `1001`
and `1010`. A second one gives each LED's distance as one of 33 classes in centimetres.
Trilateration turns the three distances into a position, which is shown on a map. The app can
also evaluate either model on dataset ZIP files and write a CSV report. The Android project
is in the inner `LiFind/` folder; `app` is its only module.

- Application ID and namespace: `com.developer27.lifind`
- SDK levels: min 26, target 34, compile 34
- Build: Gradle 8.9 (wrapper), Android Gradle Plugin 8.7.1, Kotlin 1.9.22
- Version: `versionName` 1.0.1, `versionCode` 2
- Native runtimes from Maven: OpenCV 4.14.0 and LiteRT 1.4.1

## Commands

Run these from the inner `LiFind/` folder:

```bash
bash gradlew :app:testDebugUnitTest :app:lintDebug :app:assembleRelease
bash gradlew :app:assembleDebug :app:assembleDebugAndroidTest -PlifindTestAbi=x86_64
```

- The second line builds the app and its instrumented tests for an x86_64 emulator; the
  release notes give the `adb` commands that install and run them. Never pass `lifindTestAbi`
  when building the ARM release.
- The release notes ask for JDK 17 or 21 and Android SDK 34. Set `sdk.dir` in
  `local.properties`, which is not committed, or set `ANDROID_HOME`.
- `gradlew` is committed without the executable bit, so start it with `bash`.
- Run one unit test class with
  `bash gradlew :app:testDebugUnitTest --tests "com.developer27.lifind.trilateration.TrilaterationTest"`.

## Where things are

Under `LiFind/app/src/main/java/com/developer27/lifind/`:

- `MainActivity.kt`: tracking, snapshot, typed-in distances, ZIP evaluation, opening the map.
- `camera/CameraHelper.kt`: the camera session, shutter and ISO settings.
- `videoprocessing/`: `VideoProcessor.kt` (frame pipeline and the `Settings` object),
  `YOLOLEDHelper.kt` and `YOLODISTANCEHelper.kt` (model loading, labels, output parsing, NMS),
  `SingleModelEvaluator.kt` and `DetectionMetrics.kt` (dataset evaluation and CSV).
- `trilateration/`: the LED layout, the measurement log, the solver and `MapActivity`.

Outside the app code:

- `LiFind/app/src/main/assets/`: the models, tracked with Git LFS.
- `Arduino/RoEmotion_Wristband_Arduino/`: an LED transmitter sketch for a XIAO ESP32C3
  (pins D2 and D4, 166 microseconds per step). Open the `.ino` file in the Arduino IDE.
- `hub.ipynb`: an Ultralytics HUB notebook for training a YOLO model, not used by the build.

## Things to know before changing code

- **Models are in Git LFS.** `LiFind/.gitattributes` sends `*.tflite` to LFS, and each model
  is 80 to 102 MB. Without Git LFS a checkout holds pointer files, not models.
- **Only two models are packaged.** `ignoreAssetsPattern` in `app/build.gradle.kts` leaves out
  `old_submission/` and the two `*_original_*` files. The helpers load the other two through
  `MODEL_ASSET_NAME`. Do not add, remove or rename a model without being asked.
- **Labels and geometry are in code.** The LED and distance labels are arrays in the two
  helpers, in the class order of the trained models. `LedLayout` in
  `trilateration/LedMeasurements.kt` holds the LED coordinates and the 228.6 cm sensor height.
- **`LiFind/OpenCV-4.10.0/` is not built.** `settings.gradle.kts` includes only `:app`, and
  OpenCV comes from Maven. The folder and its `build/` output are still tracked. Do not edit
  them or stage changes in them. `app/src/main/jniLibs/` is not packaged either.
- **ARM only.** `abiFilters` is `armeabi-v7a` and `arm64-v8a` unless `lifindTestAbi` is given.
- **Release signing.** The release build type uses the debug signing configuration.
- **Camera permission only.** The manifest asks for nothing else. Measurements go to the
  app's private `files/LiFind_Log.txt`.
- **The About screen is out of date.** `activity_about_xamera.xml` says version 1.0.
- **Android Studio rewrites tracked files in `LiFind/.idea/`.** Do not stage those changes.

## Writing style

Most commit subjects carry the author's initials and the date, then a sentence in the past
tense, for example "<DKA - January 31st 2026> Added in-app dataset inference for LED and
Distance Detection Models.". The latest commit uses a plain imperative subject instead:
"Fix LiFind tracking and Android compatibility".
