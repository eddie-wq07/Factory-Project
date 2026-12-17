# Astribot S1 · From launch to the last delivery

The scripted teacher decides what to try. PhysX decides what actually moves. The teacher reads the resulting robot and item positions directly from the simulator. Cameras only record the run.

```bash
~/env_isaaclab/bin/python scripts/run_mission.py
```

Open the diagram full-screen on GitHub to zoom and pan. Follow the solid arrows for the default run.

```mermaid
flowchart TD
  subgraph launch["1 · Start the warehouse"]
    A["run_mission.py<br/>Read options and launch Isaac Sim"] --> B["Isaac Lab builds one warehouse<br/>S1, stocked pallets and six rack items"]
    B --> C["Reset the scene and move S1<br/>into its travel posture"]
  end

  subgraph plan["2 · Plan one delivery"]
    D["Take the next address<br/>A2 → F8 → H4 → K3 → O8 → Q4"]
    D --> E["Choose a legal spot on the pallet<br/>or a tote for the bottle"]
    E --> F["Choose the grasp<br/>Clamp cartons between palms or pinch the bottle"]
  end

  subgraph loop["3 · Run each movement one command at a time"]
    G["Teacher reads simulator state<br/>Approach rack → grip → lift → carry → release"]
    G --> H["Follow a route around obstacles<br/>Solve for joint angles that put the hands in place"]
    H --> I["Send base speed and joint targets<br/>One command every 50 ms"]
    I --> J["env.step runs six CPU PhysX steps<br/>Each step adjusts wheel torque and drives joints"]
    J --> K["Gravity, contact and friction move the item<br/>It can slip because nothing attaches it to S1"]
    K --> L["Update item status<br/>Check for drops and settled placements"]
    L -.-> V["Optional video frame<br/>Chase view or four cameras"]
    L --> M{"Mission state?"}
    M -->|Movement in progress| G
  end

  C --> D
  F --> G
  M -->|Placed, more to sort| D
  M -->|All six placed| N["Success"]
  M -->|Drop, timeout or failed skill| O["Stop without skipping the item"]
  N --> P["Print results and finish optional MP4 or JSON<br/>Close the environment and exit Isaac Sim"]
  O --> P

  classDef decision fill:#fff1cb,stroke:#986800,color:#382700
  classDef physics fill:#e0efff,stroke:#266497,color:#103759
  classDef success fill:#dcf7e8,stroke:#277354,color:#154431
  class M decision
  class J,K physics
  class N success
```

**Why two clocks?** The teacher updates at 20 Hz. Physics runs at 120 Hz, so the wheels can correct speed and the hands can lose grip between commands.

**What counts as placed?** The item must stay settled with the hands off for half a second. Only then does the environment check its position against the planned destination.

**Trace the code** · [Runner](../scripts/run_mission.py) → [Teacher](../src/Factory_Project/sorting/teacher.py) → [Environment](../src/Factory_Project/tasks/factory_direct/config/AstribotS1/env.py) · [Physics settings](../src/Factory_Project/tasks/factory_direct/config/AstribotS1/env_cfg.py)
