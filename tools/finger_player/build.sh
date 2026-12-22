#!/bin/sh
# Build the on-tablet gesture player (hok/Finger.java) into src/hok/live/finger-player.jar.
# Needs a JDK, Android's d8 and an android.jar; say where with D8 and ANDROID_JAR if not at these places.
set -e
cd "$(dirname "$0")"
D8="${D8:-$HOME/workspace/RCA/tools/buildtools/android-15/d8}"
ANDROID_JAR="${ANDROID_JAR:-/opt/homebrew/share/android-commandlinetools/platforms/android-36/android.jar}"
[ -d /opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home ] && export JAVA_HOME=/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home && export PATH="$JAVA_HOME/bin:$PATH"
rm -rf build && mkdir -p build/classes
javac -source 11 -target 11 -nowarn -classpath "$ANDROID_JAR" -d build/classes hok/Finger.java
"$D8" --lib "$ANDROID_JAR" --min-api 26 --output build/finger-player.jar build/classes/hok/*.class
shasum -a 256 hok/Finger.java | cut -d' ' -f1 > build/source.sha256  # so that a test can tell a jar built before the last change
(cd build && zip -q finger-player.jar source.sha256)
cp build/finger-player.jar ../../src/hok/live/finger-player.jar
rm -rf build
ls -l ../../src/hok/live/finger-player.jar
