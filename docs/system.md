# Astribot S1 · From launch to the last delivery

The scripted controller (the “teacher”) reads robot and item positions from Isaac Sim, then sends a movement command. PhysX calculates what moves. The teacher uses that result to choose the next command. Cameras are optional and only record the run.

```bash
~/env_isaaclab/bin/python scripts/run_mission.py
```

Open the diagram full-screen on GitHub to zoom and pan. Follow the solid arrows for the default run.

```mermaid
flowchart TD
  subgraph launch["1 · Start the warehouse"]
    A["run_mission.py<br/>Read options and launch Isaac Sim"] --> B["Isaac Lab creates FactoryEnv<br/>Load S1, the warehouse and six rack items"]
    B --> C["Reset the scene and move S1<br/>into its travel posture"]
  end

  subgraph plan["2 · Plan one delivery"]
    D["Read the next address from the task manifest<br/>A2 → F8 → H4 → K3 → O8 → Q4"]
    D --> E["Choose a legal spot on the pallet<br/>or a tote for the bottle"]
    E --> F["Choose the grasp<br/>Clamp cartons between palms or pinch the bottle"]
  end

  subgraph loop["3 · Run each movement one command at a time"]
    G["Teacher reads simulator state<br/>Approach rack → grip → lift → carry → release"]
    G --> H["Drive along an A* route and dock<br/>Use inverse kinematics to position the hands"]
    H --> I["Send 25 values every 50 ms<br/>3 base velocities and 22 joint targets"]
    I --> J["env.step advances CPU PhysX six times<br/>Adjust wheel torque and track joint targets"]
    J --> K["Gravity, contact and friction move the item<br/>It can slip because nothing attaches it to S1"]
    K --> L["Update item status<br/>Check for drops and settled placements"]
    L -.-> V["Optional video frame<br/>Chase view or four cameras"]
    L --> M{"Mission state?"}
    M -->|Continue or retry| G
  end

  C --> D
  F --> G
  M -->|Placed, more to sort| D
  M -->|All six placed| N["Success"]
  M -->|Drop, timeout or unrecoverable failure| O["Stop without skipping the item"]
  N --> P["Print results and save any requested MP4 and JSON<br/>Close the environment and exit Isaac Sim"]
  O --> P

  classDef decision fill:#fff1cb,stroke:#986800,color:#382700
  classDef physics fill:#e0efff,stroke:#266497,color:#103759
  classDef success fill:#dcf7e8,stroke:#277354,color:#154431
  class M decision
  class J,K physics
  class N success
```

**Why two clocks?** The teacher sends commands at 20 Hz. At 120 Hz, the base controller compares actual speed with requested speed and adjusts wheel torque. PhysX also checks contact at each step, so a carton can slip between commands.

**What counts as placed?** After half a second of hands-off rest, the environment checks a carton’s position and orientation against the planned stack, or the bottle’s position inside its tote. The simulation calls `_update_task_state()` through `_get_rewards()` even during scripted runs.

**Trace the code** · [Runner](../scripts/run_mission.py) → [Teacher](../src/Factory_Project/sorting/teacher.py) → [Environment](../src/Factory_Project/tasks/factory_direct/config/AstribotS1/env.py) · [Physics settings](../src/Factory_Project/tasks/factory_direct/config/AstribotS1/env_cfg.py)
