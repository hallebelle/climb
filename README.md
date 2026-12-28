# Hill Climb Racing for Miyoo Mini

Runs the Android version of **Hill Climb Racing 1.48.1** on the **Miyoo Mini** with OnionOS, at 640x480 and up to 60 frames per second. The game's own ARMv7 library is loaded by a small program that stands in for Android and draws the graphics on the CPU.

The game is not included: you need your own `1.48.1` APK, the one for Android 4.2 and later. Other versions are not supported.

## Build

On Linux x86_64 or Windows with WSL, with `curl`, `tar`, `xz` and `python3` (no Docker):

1. Copy the APK into this folder. Any file name will do.
2. Run:

   ```sh
   ./build.sh
   ```

The script downloads the compiler (280 MB) to a temporary folder, needs about 2 GB free while it runs, and deletes it at the end. The result is `dist/HillClimbRacing-MiyooMini.zip`.

The ZIP contains the game from your APK: keep it for yourself.

## Build with GitHub Actions

The workflow in `.github/workflows/build.yml` runs on every push and pull request. You can also start it from **Actions → Build → Run workflow**.

1. Open the finished run and download the `HillClimbRacing-MiyooMini` artifact.
2. Extract it at the root of the SD card.
3. Copy your `1.48.1` APK into `Roms/PORTS/Games/HillClimbRacing`.

The workflow never needs the APK, so do not commit it. This package has no menu icon; a local build takes it from your APK.

## Install

1. Extract the ZIP at the root of the SD card.
2. On the console open **Games → Ports**, press **SELECT** and choose **Refresh all roms**.
3. Start **Racing → Hill Climb Racing**.

The first start takes longer, because it writes about 33 MB of converted pictures to `userdata/cache`. That folder can be deleted: the game makes it again.

To update, extract the new ZIP over the old one: saves are kept. They are in `Roms/PORTS/Games/HillClimbRacing/userdata`. Coins made with the older port of version 1.0.0 are not carried over, and its APK in the game folder can be deleted.

## Controls

| Button | Action |
| :--- | :--- |
| **R1 / R2** | Gas |
| **L1 / L2** | Brake, then reverse |
| **D-Pad** | Move the pointer |
| **A** | Tap where the pointer is; at the start it is on **START** |
| **B / START / SELECT** | Pause / back |
| **MENU** | Save and quit |

**MENU** in the middle of a race leaves it the way the game's pause menu does, which keeps the coins, and takes about two seconds. Press it again to quit at once and lose them.

The game runs offline: ads, purchases, weekly events and cloud saves do not work. In the heaviest stages some frames are skipped, but the game keeps its normal speed.

## If something goes wrong

Every run writes `Roms/PORTS/Games/HillClimbRacing/hcr_test.log` on the SD card.

## Source layout

| Folder | Contents |
| :--- | :--- |
| `src/hcr` | The port: fake Android layer, OpenGL ES 2 drawn on the CPU, sound, buttons |
| `src/loader`, `src/apk`, `src/platform` | Library loader, APK reader and screen, from ZenoniaMini |
| `sd` | Files copied as they are to the SD card |
| `tools` | Creates the ZIP |

## Credits

Based on [ZenoniaMini](https://github.com/Fnava1/ZenoniaMini). Sound decoding by [stb_vorbis](https://github.com/nothings/stb) (public domain). Hill Climb Racing belongs to Fingersoft; this project is not affiliated with them.
