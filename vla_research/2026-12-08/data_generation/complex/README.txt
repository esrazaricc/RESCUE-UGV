RESCUE complex RGB-D teacher data collection
Run in existing WSL .venv_flir. Requires local original world and meshes, gz transport13 and msgs10.
python -m unittest -v test_complex
python -u generate_complex.py
Optional --pilot captures 3 groups; default captures 24 groups. No ROS or actuator interfaces. New unique GZ_PARTITION; terminates only own child process. Source world is not modified. The reference SDF is for offline structural tests, not runtime assets.
96 target captures, 4 views per location, 24 groups, 12 train/4 val/8 test groups. Third victim neighborhood held out from camera placement training. Same layout and human mesh, not an independent world. Virtual cameras may be unreachable by robot; labels are visibility only. Depth values are raw camera depth, not verified approach distance. Exact common sim timestamp required. Tiny masks (<20 px) tagged uncertain. No action labels. Partial archive also saved on failure. Live render/transport not tested here. Original world mesh assets must exist locally. Separate server can consume RAM/GPU; Ctrl+C if overloaded.
