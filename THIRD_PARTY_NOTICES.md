# Third-party notices

The repository is MIT-licensed (see `LICENSE`) except for the files below, which keep the terms of the code they came from.

| Files | Origin | License |
|---|---|---|
| `sim_2d/env1-box-arrange.py`, `sim_2d/env1_create.py`, `sim_2d/prompt_env1.py`, original parts of `sim_2d/LLM.py` | Y. Chen et al., BoxNet (ICRA 2024) | MIT, `sim_2d/LICENSE-Chen2024-BoxNet` |
| `sim_3d_mujoco/exec/harness/zone_solo_cyan_likelihood_field.py`, `zone_solo_cyan_amcl_update.py`, `zone_solo_cyan_global_start.py`, `zone_solo_cyan_augmented_start.py` | Python ports of algorithms from navigation2 `nav2_amcl` (commit 235fc5ce) and ROS navigation `amcl` `pf.c` (commit f44bb1fc), B. Gerkey, K. Stoy et al. | LGPL-2.1-or-later, `licenses/LGPL-2.1.txt` |
| Bresenham-derived portion of `sim_3d_mujoco/exec/harness/grid_acceleration.py` | navigation2, Willow Garage, Inc. | BSD, notice kept in the file |
| Filter structure in `sim_3d_mujoco/exec/harness/owncam_localizer.py` | PythonRobotics (A. Sakai) | MIT, notice kept in the file |
