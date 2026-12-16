# VIEW03 supervisor_nav_guncel, offline arrival checks only.
from base64 import b64decode
from binascii import Error as Base64Error
from hashlib import sha256
import math
PRECISION_ARRIVAL_BAND_M=(1.8,2.)
def angle(a): return abs(math.atan2(math.sin(a),math.cos(a)))
def vector(value, size):
    if (not isinstance(value, list) or len(value) != size
            or any(type(x) not in (float, int) or not math.isfinite(x) for x in value)):
        raise ValueError('INVALID_COORDINATES')
    return [float(x) for x in value]
def observe_arrival(report, evidence):
    """Associate trusted perception evidence with a recorded staging arrival."""
    victim = report.get('victim')
    if report['status'] != 'REACHED_AND_STOPPED' or not victim:
        raise ValueError('OBSERVATION_REQUIRES_VERIFIED_STAGING_ARRIVAL')
    if (not isinstance(evidence, dict) or evidence.get('task_id') != report['task_id'] or evidence.get('victim_id') != victim['id']
            or evidence.get('frame') != 'map' or evidence.get('confirmed') is not True):
        raise ValueError('VICTIM_EVIDENCE_MISMATCH')
    pose = report['final_pose']
    observations = evidence.get('observations', [])
    if not isinstance(observations, list) or not 2 <= len(observations) <= 20:
        raise ValueError('TWO_INDEPENDENT_OBSERVATIONS_REQUIRED')
    stamps = set()
    fingerprints = set()
    for observation in observations:
        if not isinstance(observation, dict):
            raise ValueError('INVALID_ARRIVAL_OBSERVATION')
        stamp = observation.get('stamp_ns')
        xy = vector(observation.get('xy'), 2)
        source_pose = vector(observation.get('robot_pose'), 3)
        if (type(stamp) is not int or stamp <= report['arrival_clock_ns']
                or not .0 <= (stamp - report['arrival_clock_ns']) / 1e9 <= 15.
                or math.dist(source_pose[:2], pose[:2]) > .15 or angle(source_pose[2]-pose[2]) > .25
                or math.dist(xy, victim['xy']) > .30 or not 1.8 <= math.dist(xy, pose[:2]) <= 2.30):
            raise ValueError('INVALID_ARRIVAL_OBSERVATION')
        payload = observation.get('sensor_content_b64')
        if not isinstance(payload, str) or not 1 <= len(payload) <= 4_000_000:
            raise ValueError('INVALID_SENSOR_CONTENT')
        try:
            raw = b64decode(payload, validate=True)
        except (Base64Error, ValueError) as exc:
            raise ValueError('INVALID_SENSOR_CONTENT') from exc
        content_hash = sha256(raw).hexdigest()
        if not raw or stamp in stamps or content_hash in fingerprints:
            raise ValueError('DUPLICATE_SENSOR_OBSERVATION')
        stamps.add(stamp)
        fingerprints.add(content_hash)
    if len(stamps) < 2:
        raise ValueError('TWO_INDEPENDENT_OBSERVATIONS_REQUIRED')
    return dict(status='OBSERVATION_CONFIRMED', evidence_count=len(stamps), sensor_content_sha256=sorted(fingerprints), victim_id=victim['id'])
def precision_arrival(report):
    """Final distance check after a PRECISION task has verifiably stopped.

    Uses the recorded final (AMCL map) pose and the request's victim xy. It only narrows
    what counts as a precision arrival; it never authorizes motion.
    """
    distance = math.dist(report['final_pose'][:2], report['victim']['xy'])
    verified = PRECISION_ARRIVAL_BAND_M[0] <= distance <= PRECISION_ARRIVAL_BAND_M[1]
    return dict(distance_m=distance, band_m=list(PRECISION_ARRIVAL_BAND_M), verified=verified,
                pose_source='recorded_final_pose_map', victim_source='request_victim_xy')
