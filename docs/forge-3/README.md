# Forge 3.0 · Visual Game Intelligence

## Release outcome

A Linux user opens Vision Trainer, selects a compatible offline game, outlines rewards and controls visually, demonstrates a few moves, and hands the same game to a learner. They can start with an included game without a GPU, a paid service, or a game source tree. A visible indicator distinguishes live actions, demonstrations, simulations and observation only.

## Module order

| Module | Deliverable | Acceptance |
| --- | --- | --- |
| [01 · Vision](01-vision.md) | Window picker, preview, region editor, exchange format | Local example and real screen share take the same path |
| [02 · Linux](02-linux.md) | Downloadable local companion and calibration game | Focus-bound actions, stop and recovery tested on X11 |
| [03 · Learning](03-learning.md) | Six methods, Auto, portable weights, resource tiers | Bounded updates, imitation, deterministic inference, smoke tests |
| [04 · Games](04-games.md) | Seven practice categories with trained examples | Watch, practice, take over and inspect behavior |
| [05 · Release](05-release.md) | Version, offline updates, tests, Pages | Old workflows pass and a live URL opens the new trainer |

Commit this plan before code. Land coherent milestones on a development branch with a fast-forward integration into main. Record actual checks and remaining physical-device limitations. Keep the existing studio, earlier training exports, legacy games and .forja projects usable.

## Product boundaries

Work on games users own or have permission to automate. External games must be local, offline, windowed and compatible with capture and synthetic inputs. Respect capture denial, focus, operating-system permissions and game restrictions. No injection into game processes, online competition, credentials, security bypass, remote desktop service, privileged input daemon or global input recording. A user must deliberately start control. No promise that every game, compositor or GPU will work.
