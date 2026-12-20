RESCUE-VLA REFERENCE V1

Learned VLA actions:
EXPLORE, VERIFY, APPROACH, REPORT, STOP

Additional advisory mission decisions:
CHANGE_VIEWPOINT, REPLAN, NEXT_VICTIM

Model: Masked Temporal VLA V2 initial
Rejected V8 training weights are not included.

Inputs and outputs:
See rescue_vla_masked_export_v2.py (NAMES and OUT).

Navigation:
See NAVIGATION_INTERFACE.md.

Development only.
Use mock navigation interfaces.
No direct actuator commands.
No autonomous motion authorization.
STOP has priority over all mission decisions.

Repository:
https://github.com/esrazaricc/RESCUE-UGV

Navigation integration branch:
esra/supervisor-integration-20261213-202439

