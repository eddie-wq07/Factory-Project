# Astribot S1 warehouse sorting

One mobile robot takes six items from a rack and delivers them in order **A2 → F8 → H4 → K3 → O8 → Q4**. It squeezes cartons between its palms and pinches the bottle with a gripper. Contact and friction carry the load. Nothing attaches the item to the robot.

[![Chase, head and wrist views](recordings/sorting-mission/preview.gif)](recordings/sorting-mission/mission_pov_4x.mp4)

[System walkthrough](docs/system.md) · [Full mission at 4×](recordings/sorting-mission/mission_4x.mp4) · [Baseline metrics](recordings/sorting-mission/mission_report.json)

## Run from the repository root

Use Python 3.12 with Isaac Sim 6.2, Isaac Lab with PhysX, Gymnasium and PyTorch. Planning also uses NumPy, OpenCV, Pinocchio (`pin`), Pink (`pin-pink`) and DAQP. Recording uses ImageIO and imageio-ffmpeg. Set `PY` to your simulator interpreter.

Fetch the Git LFS assets first. The warehouse references NVIDIA’s hosted Full Warehouse scene, so the first load needs network access.

```bash
git lfs pull
PY=~/env_isaaclab/bin/python
$PY scripts/run_mission.py --seed 0 --report outputs/mission.json
$PY scripts/run_mission.py --viz kit
$PY scripts/run_mission.py --record demo --pov
PYTHONPATH=src $PY -m pytest -q
```

The first run is headless. The next two commands are alternatives for watching live or saving four views to `recordings/sorting-mission/demo.mp4`. Omit `--pov` for the chase camera alone. The scripts load local source through `sim_bootstrap.py`. The [template installation guide](docs/development.md) assumes a separate Isaac Lab checkout and its default installation omits Isaac Sim.

## How a delivery works

1. **Plan** — The scripted controller reads positions directly from the simulator, checks stack rules and selects a destination. A* finds a route through the occupancy map.
2. **Move** — Inverse kinematics turns hand poses into joint targets. At 20 Hz the controller sends base velocity and joint targets to `FactoryProject-Factory-ASTRIBOTS1-Direct`. CPU PhysX advances six steps per command at 120 Hz, adjusting wheel torque and resolving contacts.
3. **Verify** — Once the robot releases the item and it settles for half a second, the environment checks placement. A drop, timeout or unrecoverable failure ends the run. The seed-0 baseline placed all six with no drops. Small docking errors can still cause slips.

## Where to look

| Path | Purpose |
| --- | --- |
| [scripts/](scripts/) | Launch, record, inspect and rebuild scenes |
| [sorting/](src/Factory_Project/sorting/) | Scripted skills, routes, arm motion and stacking rules |
| [factory_direct/](src/Factory_Project/tasks/factory_direct/config/AstribotS1/) | Robot control, physics settings and mission checks |
| [assets/](src/Factory_Project/assets/) | Robot, warehouse, task manifest, map and validation tools |
| [tests/](tests/) | Registration, navigation and placement checks |

The manager-based and multi-agent tasks and original agent configurations remain as Isaac Lab templates. The scripted mission uses no trained policy.

## History and possible extensions

Earlier imitation learning experiments failed to place items in closed loop. A reinforcement learning grasp worked in isolation. Their code and demonstration pipeline have been retired. The [task notes](docs/sorting-task.md) and [policy design](docs/policy-arch.md) preserve those results and include historical commands.

Future work could collect demonstrations from the script or VR teleoperation, revisit imitation learning and reinforcement learning, and use real robot logs to calibrate friction, actuator response and docking error in simulation.
