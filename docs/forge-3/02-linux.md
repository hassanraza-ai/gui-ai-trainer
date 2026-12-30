# 02 · Linux companion

Use a local Python desktop app with an explicit window selection step and no network listener. Package an ordinary-user launch path, dependencies, troubleshooting and a standalone practice window. Load the trainer configuration from a portable folder. Show the selected target, preview, live reward, current action, runs, sampling rate and model status.

- Detect X11 and Wayland. Support capture and control for compatible X11 windows. For native Wayland, support browser capture through the user's screen picker where available, built-in exercises and the existing opt-in HTML controller. Disable unsupported desktop control and explain why. Do not emulate a global keyboard on Wayland.
- Select a window deliberately, validate it, and use bounded capture. Show a countdown before arming. Require active target focus on every action. Disarm on target loss, focus change, stop, capture failure, timeout or exit. Include a visible stop button and an emergency key. Support only the configured game keys and explicit restart action. Never synthesize system shortcuts.
- During Teach, sample only selected game inputs while the selected window is focused. Allow switching to learning or greedy playback. Drop images after extracting features. Keep weights local. Configure a terminal match and a dedicated restart region before enabling an automated restart. Rate-limit resets.
- Run an Xvfb integration exercise with a real test window, keyboard events and focus loss. Document which behavior still needs a physical desktop.
