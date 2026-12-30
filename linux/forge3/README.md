# Forge 3.0 for Ubuntu

## Choose a route

| Session | What works |
| --- | --- |
| Xorg / X11 | Target a compatible, already-running window. An isolated game is also available. |
| Wayland with XWayland | The launcher runs a separate X11 game using Xvfb. You see its preview and control it from Forge. A running native Wayland game cannot receive desktop input through Forge. |
| Browser only | [Window setup and practice](https://hassanraza-ai.github.io/gui-ai-trainer/#vision), the existing [arcade and HTML coach](https://hassanraza-ai.github.io/gui-ai-trainer/#games), and local image setup. Browser screen sharing depends on the desktop picker and browser support. |

### First run

Open [Vision Trainer](https://hassanraza-ai.github.io/gui-ai-trainer/#vision). For practice you can immediately download the Linux trainer with Lite selected. Extract the ZIP to its own folder, open a terminal inside that folder and install the small CPU dependencies once.

```bash
sudo apt update
sudo apt install python3-tk python3-numpy python3-pil.imagetk python3-xlib xvfb xauth tesseract-ocr
bash start.sh --isolated
```

This starts Signal Catch with a matching practice setup. On Wayland, the isolated mode needs XWayland for the trainer window. Xvfb provides a private display for the game. This is a display separation mechanism, not a sandbox for untrusted software. Never run the trainer as root.

1. Make sure the preview shows Signal Catch. If it is blank, press **Pick game** once the game is ready. Keep the trainer focused.
2. Choose **Teach** and hold the left and right arrow keys to catch the falling cells. **F8** stops the run. Only the configured game actions are sampled in Teach.
3. Press **AI plays** to watch the policy, or **Learn** for online practice with the selected method. Episodes also have a 240-sample horizon. Rewards on the practice task reflect changes in the bar and relative positions. The game keeps running between modes.
4. Use **Save AI** before switching setups or closing. **Load AI** requires the same configuration. Closing the trainer ends a game it launched in isolated mode. Save any progress first.

## Your own game

Use only compatible offline games you own or have permission to automate. Save game progress before testing. Keep game windows visible and use windowed mode. The trainer uses window-targeted X11 events. Some engines ignore those events or have an unreadable rendering surface. Respect those restrictions. Use browser exercises or your own HTML game if incompatible.

In the browser choose **Select window** and share only the game with audio off, or open a screenshot. Choose **Freeze**, pick a region type and drag across the feature. Coordinates are relative to the shared image, which fills the preview. Match the same window content and crop in the desktop game. Correct coordinates and reference colors manually if needed. Download the ZIP or use **Save setup** to export only the JSON. **Open setup** replaces the active configuration and resets the in-memory agent.

- **Play area** crops the grayscale features. Leave it empty to use the full window.
- **Health or progress** measures how much of a region matches its reference color. Sample a filled bar, set its weight and check the live match. Negative weights reverse the reward.
- **Numeric score** reads an integer with Tesseract once per second. Keep labels out of the crop. Score changes contribute at most one unit times the weight per reading. OCR can make mistakes and slow down sampling. Omit it on slow systems.
- **Player color** and **Finish marker** track centroids inside their respective search regions. Expand the rectangles to cover travel and choose distinct colors. Approaching the goal adds reward. The finish threshold also rewards a rising color match.
- **Game over** requires a sustained match in a solid-color patch. The default stops control. To restart automatically, also mark **Restart button**, enable restart explicitly and test the placement. The trainer clicks the center of that region in the selected window once per valid detection. It stops on a stuck marker.
- Screenshots and raw frames are not included in saved profiles or agents. The Linux trainer does not open a network listener. Limit sessions to 15 minutes, then re-arm.

For a running Xorg game, launch the following command.

```bash
bash start.sh
```

Press **Pick game**, then focus your game within three seconds. Verify the preview before arming. Choose **Teach**, **Learn** or **AI plays** and return focus to that same game during the countdown. Switching windows stops control. Leave the game in the foreground. Use **F8** to stop. Closing the trainer leaves an independently launched game running.

For an X11-compatible game inside a separate display on either session, use an absolute path and arguments. The launcher changes into its own directory. Use a single-window game with no launcher or login. Keyboard input in Teach is forwarded from the focused trainer window. Forge selects the largest visible window inside the new display. Switch away to disarm. This mode may use software rendering and is intended for lightweight games.

```bash
bash start.sh --isolated /absolute/path/to/your-game
```

## Methods

Auto chooses Q-learning for Lite or at most two mapped keys, and neuroevolution for larger layouts on Balanced or Performance. **Imitation** uses Teach and AI plays. Q-learning operates on quantized brightness, movement and detected coordinates. Evolution evaluates six candidate controllers per generation. Input is one action at a time, with a neutral action. No simultaneous chords, pointer aiming or controller drivers.

Deep methods are optional. Use a dedicated virtual environment that can access Ubuntu's Tk, Pillow and Xlib. The CPU install below avoids the CUDA download.

```bash
sudo apt install python3-venv
/usr/bin/python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
FORGE_PYTHON="$PWD/.venv/bin/python" bash start.sh
```

Choose a matching method in the visual setup before downloading, or load your saved setup in the running companion. **DQN** uses replay and a target network. **PPO** updates a categorical policy on short trajectories. **SAC** maps continuous steering to left or right key duration with a neutral dead zone. The duration resolution depends on desktop scheduling. Checkpoints retain learned parameters, demonstrations as weights and counts. Optimizers, replay, random number state, partial rollouts and unfinished evolutionary candidates restart. CUDA needs a compatible PyTorch installation and explicit selection. Lite always uses CPU.

| Profile | Grayscale | Pooled side | Target Hz | Replay cap |
| --- | --- | --- | --- | --- |
| Lite | 84 × 84 | 7 | 8 | 512 |
| Balanced | 128 × 128 | 10 | 12 | 1600 |
| Performance | 192 × 192 | 14 | 18 | 4096 |

These are targets. Check actual Hz in the trainer. Fewer reward regions, smaller game windows and disabling OCR reduce load. If the preview is black, the target ignores keys or the window changes, stop with F8 and use the included practice target to check the setup. The trainer needs a visible 24-bit X11 window between 96 × 64 and 4096 × 2304. To uninstall, close Forge, save your checkpoints elsewhere and remove only the extracted folder. Ubuntu dependencies may be shared with other programs.
