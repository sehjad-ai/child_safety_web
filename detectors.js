export const DEFAULT_FALL_CONFIG = {
  historySeconds: 2.5,
  sensitivity: 1.0,
  cooldownSeconds: 8.0,
  groundDwellSeconds: 0.7,
  possibleFallTimeoutSeconds: 2.5,
  fallScoreThreshold: 65.0,
  possibleFallScoreThreshold: 38.0,
  horizontalAngleDeg: 52.0,
  uprightAngleDeg: 28.0,
  suddenAngleChangeDeg: 28.0,
  suddenVerticalVelocity: 0.42,
  walkingVelocityThreshold: 0.08,
  suddenPoseChangeRate: 0.55,
  lowHipYThreshold: 0.62,
  weightVerticalMovement: 25.0,
  weightAngleChange: 25.0,
  weightHorizontalPosition: 20.0,
  weightPoseChange: 15.0,
  weightGroundDwell: 15.0,
};

export const DEFAULT_HIT_CONFIG = {
  enabled: true,
  historySeconds: 1.2,
  sensitivity: 1.0,
  cooldownSeconds: 8.0,
  minStrikeWristVelocity: 1.15,
  strikeWristVelocity: 1.65,
  minClosingSpeed: 0.65,
  contactDistanceFactor: 0.85,
  recoilVelocityThreshold: 0.3,
  hitScoreThreshold: 70.0,
  weightWristSpeed: 55.0,
  weightProximity: 25.0,
  weightTargetRecoil: 20.0,
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function getPoint(obs, name, minVis) {
  const pt = obs.landmarks[name];
  if (!pt || pt.visibility < minVis) return null;
  return pt;
}

function midpoint(obs, aName, bName, minVis) {
  const a = getPoint(obs, aName, minVis);
  const b = getPoint(obs, bName, minVis);
  if (a && b) return [(a.x + b.x) * 0.5, (a.y + b.y) * 0.5];
  if (a) return [a.x, a.y];
  if (b) return [b.x, b.y];
  return null;
}

export class FallDetector {
  constructor(config = {}) {
    this.config = { ...DEFAULT_FALL_CONFIG, ...config };
    this.history = [];
    this.state = 'NO PERSON';
    this.alarmActive = false;
    this.cooldownUntil = 0;
    this.possibleFallSince = null;
    this.groundDwellSince = null;
    this.peakImpactScore = 0;
    this.uprightRecoverySince = null;
  }

  setSensitivity(val) {
    this.config.sensitivity = clamp(val, 0.4, 2.0);
  }

  setCooldown(sec) {
    this.config.cooldownSeconds = Math.max(1.0, sec);
  }

  dismissAlarm(now) {
    if (this.alarmActive) {
      this.alarmActive = false;
      this.cooldownUntil = now + this.config.cooldownSeconds;
      this.possibleFallSince = null;
      this.groundDwellSince = null;
      this.peakImpactScore = 0;
      this.uprightRecoverySince = null;
      this.state = 'NORMAL';
    }
  }

  update(obs, minVis = 0.45) {
    const t = obs.timestamp;
    let cooldownRemaining = Math.max(0, this.cooldownUntil - t);

    if (!obs.detected) {
      this.pruneHistory(t);
      if (!this.alarmActive) this.state = 'NO PERSON';
      return {
        timestamp: t,
        state: this.state,
        fallScore: 0,
        alarmActive: this.alarmActive,
        newlyTriggered: false,
        autoCleared: false,
        cooldownRemaining,
        torsoAngleDeg: 0,
        verticalVelocity: 0,
        groundDwellElapsed: 0,
        reason: 'No person detected in frame.',
      };
    }

    const metrics = this.extractMetrics(obs, minVis);
    if (!metrics) {
      this.pruneHistory(t);
      if (!this.alarmActive) this.state = 'NO PERSON';
      return {
        timestamp: t,
        state: this.state,
        fallScore: 0,
        alarmActive: this.alarmActive,
        newlyTriggered: false,
        autoCleared: false,
        cooldownRemaining,
        torsoAngleDeg: 0,
        verticalVelocity: 0,
        groundDwellElapsed: 0,
        reason: 'Key torso landmarks not visible.',
      };
    }

    this.history.push(metrics);
    this.pruneHistory(t);

    const verticalVelocity = this.computeVerticalVelocity(metrics);
    const angleChangeDeg = this.computeAngleChange(metrics);
    const poseChangeRate = this.computePoseChangeRate(metrics);

    const isHorizontal = metrics.torsoAngleDeg >= this.config.horizontalAngleDeg;
    const isLow = metrics.hipMid[1] >= this.config.lowHipYThreshold;
    const isUpright = metrics.torsoAngleDeg <= this.config.uprightAngleDeg;

    if (isHorizontal || (isLow && metrics.torsoAngleDeg >= 42)) {
      if (this.groundDwellSince === null) this.groundDwellSince = t;
    } else {
      this.groundDwellSince = null;
    }

    const groundDwellElapsed =
      this.groundDwellSince !== null ? t - this.groundDwellSince : 0;

    const breakdown = this.computeScoreBreakdown(
      verticalVelocity,
      angleChangeDeg,
      metrics.torsoAngleDeg,
      poseChangeRate,
      groundDwellElapsed
    );
    const rawScore =
      breakdown.verticalMovement +
      breakdown.angleChange +
      breakdown.horizontalPosition +
      breakdown.poseChange +
      breakdown.groundDwell;
    let fallScore = clamp(rawScore * this.config.sensitivity, 0, 100);

    let newlyTriggered = false;
    let autoCleared = false;
    let reason = '';

    if (this.alarmActive) {
      if (isUpright && !isLow) {
        if (this.uprightRecoverySince === null) {
          this.uprightRecoverySince = t;
        } else if (t - this.uprightRecoverySince >= 0.4) {
          this.alarmActive = false;
          this.cooldownUntil = t + this.config.cooldownSeconds;
          cooldownRemaining = this.config.cooldownSeconds;
          this.possibleFallSince = null;
          this.peakImpactScore = 0;
          this.uprightRecoverySince = null;
          this.state = 'NORMAL';
          autoCleared = true;
          reason = 'Person stood back up; alarm cleared automatically.';
        }
      } else {
        this.uprightRecoverySince = null;
        this.state = 'FALL DETECTED';
        reason = 'Fall alarm active (person still down).';
      }
    } else {
      const inCooldown = cooldownRemaining > 0;
      const hasSudden =
        verticalVelocity >= this.config.suddenVerticalVelocity * 0.75 ||
        angleChangeDeg >= this.config.suddenAngleChangeDeg * 0.8 ||
        poseChangeRate >= this.config.suddenPoseChangeRate * 0.8;

      if (!inCooldown) {
        if (fallScore >= this.config.possibleFallScoreThreshold && hasSudden) {
          if (this.possibleFallSince === null) this.possibleFallSince = t;
          this.peakImpactScore = Math.max(this.peakImpactScore, fallScore);
        }

        if (this.possibleFallSince !== null) {
          const elapsedPossible = t - this.possibleFallSince;
          const effectiveScore = clamp(
            Math.max(fallScore, this.peakImpactScore * 0.85 + breakdown.groundDwell),
            0,
            100
          );
          if (
            effectiveScore >= this.config.fallScoreThreshold &&
            groundDwellElapsed >= this.config.groundDwellSeconds
          ) {
            this.alarmActive = true;
            this.state = 'FALL DETECTED';
            newlyTriggered = true;
            fallScore = effectiveScore;
            reason = `FALL DETECTED (score=${fallScore.toFixed(1)})`;
          } else if (
            elapsedPossible > this.config.possibleFallTimeoutSeconds &&
            !isHorizontal
          ) {
            this.possibleFallSince = null;
            this.peakImpactScore = 0;
          }
        }
      }

      if (!this.alarmActive) {
        if (this.possibleFallSince !== null && !inCooldown) {
          this.state = 'POSSIBLE FALL';
          reason = `Possible fall (score=${fallScore.toFixed(1)}); checking ground dwell.`;
        } else {
          [this.state, reason] = this.classifyNonFall(
            metrics,
            verticalVelocity,
            poseChangeRate,
            inCooldown
          );
        }
      }
    }

    return {
      timestamp: t,
      state: this.state,
      fallScore: Math.round(fallScore * 10) / 10,
      alarmActive: this.alarmActive,
      newlyTriggered,
      autoCleared,
      cooldownRemaining: Math.round(cooldownRemaining * 10) / 10,
      torsoAngleDeg: Math.round(metrics.torsoAngleDeg * 10) / 10,
      verticalVelocity: Math.round(verticalVelocity * 1000) / 1000,
      groundDwellElapsed: Math.round(groundDwellElapsed * 100) / 100,
      reason,
    };
  }

  extractMetrics(obs, minVis) {
    const sh = midpoint(obs, 'left_shoulder', 'right_shoulder', minVis);
    const hp = midpoint(obs, 'left_hip', 'right_hip', minVis);
    if (!sh || !hp) return null;
    const dx = sh[0] - hp[0];
    const dy = hp[1] - sh[1];
    const torsoLength = Math.hypot(dx, dy);
    if (torsoLength < 1e-4) return null;
    const cosTheta = clamp(dy / torsoLength, -1, 1);
    const torsoAngleDeg = (Math.acos(cosTheta) * 180) / Math.PI;
    const kneeMid = midpoint(obs, 'left_knee', 'right_knee', minVis * 0.8);
    return {
      timestamp: obs.timestamp,
      shoulderMid: sh,
      hipMid: hp,
      torsoAngleDeg,
      torsoLength,
      bodyCenterY: (sh[1] + hp[1]) * 0.5,
      kneeMid,
    };
  }

  pruneHistory(now) {
    const cutoff = now - this.config.historySeconds;
    while (this.history.length > 0 && this.history[0].timestamp < cutoff) {
      this.history.shift();
    }
  }

  getReferenceFrame(now, lookbackS) {
    if (this.history.length < 2) return null;
    const targetT = now - lookbackS;
    let best = null;
    let bestDiff = Infinity;
    for (const item of this.history) {
      if (now - item.timestamp < 0.12) continue;
      const diff = Math.abs(item.timestamp - targetT);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = item;
      }
    }
    return best;
  }

  computeVerticalVelocity(curr) {
    let best = 0;
    for (const lb of [0.25, 0.45, 0.7]) {
      const ref = this.getReferenceFrame(curr.timestamp, lb);
      if (!ref) continue;
      const dt = curr.timestamp - ref.timestamp;
      if (dt <= 0.05) continue;
      const vel = (curr.bodyCenterY - ref.bodyCenterY) / dt;
      if (vel > best) best = vel;
    }
    return best;
  }

  computeAngleChange(curr) {
    let best = 0;
    for (const lb of [0.3, 0.6, 1.0]) {
      const ref = this.getReferenceFrame(curr.timestamp, lb);
      if (!ref) continue;
      const delta = curr.torsoAngleDeg - ref.torsoAngleDeg;
      if (delta > best) best = delta;
    }
    return best;
  }

  computePoseChangeRate(curr) {
    const ref = this.getReferenceFrame(curr.timestamp, 0.35);
    if (!ref) return 0;
    const dt = curr.timestamp - ref.timestamp;
    if (dt <= 0.05) return 0;
    const dSh = Math.hypot(
      curr.shoulderMid[0] - ref.shoulderMid[0],
      curr.shoulderMid[1] - ref.shoulderMid[1]
    );
    const dHp = Math.hypot(
      curr.hipMid[0] - ref.hipMid[0],
      curr.hipMid[1] - ref.hipMid[1]
    );
    return ((dSh + dHp) * 0.5) / dt;
  }

  computeScoreBreakdown(vVel, dAngle, angle, poseRate, dwell) {
    const c = this.config;
    const vRatio = clamp(vVel / Math.max(1e-5, c.suddenVerticalVelocity), 0, 1);
    const aRatio = clamp(dAngle / Math.max(1e-5, c.suddenAngleChangeDeg), 0, 1);
    let hRatio = 0;
    if (angle >= c.horizontalAngleDeg) {
      hRatio = clamp((angle - 30) / Math.max(1e-5, c.horizontalAngleDeg - 30), 0, 1);
    } else if (angle >= 35) {
      hRatio = 0.35 * ((angle - 35) / Math.max(1e-5, c.horizontalAngleDeg - 35));
    }
    const pRatio = clamp(poseRate / Math.max(1e-5, c.suddenPoseChangeRate), 0, 1);
    const gRatio = clamp(dwell / Math.max(1e-5, c.groundDwellSeconds), 0, 1);
    return {
      verticalMovement: vRatio * c.weightVerticalMovement,
      angleChange: aRatio * c.weightAngleChange,
      horizontalPosition: hRatio * c.weightHorizontalPosition,
      poseChange: pRatio * c.weightPoseChange,
      groundDwell: gRatio * c.weightGroundDwell,
    };
  }

  classifyNonFall(metrics, vVel, poseRate, inCooldown) {
    const c = this.config;
    const cd = inCooldown ? ' (cooldown)' : '';
    let bentKnees = false;
    if (metrics.kneeMid && Math.abs(metrics.kneeMid[1] - metrics.hipMid[1]) < metrics.torsoLength * 0.55) {
      bentKnees = true;
    }
    if (metrics.torsoAngleDeg >= c.horizontalAngleDeg) {
      return ['SITTING', `Low/horizontal posture without fall impact${cd}.`];
    }
    if (bentKnees || (metrics.hipMid[1] >= c.lowHipYThreshold && Math.abs(vVel) < 0.25)) {
      return ['SITTING', `Sitting, kneeling, or crouching${cd}.`];
    }
    if (metrics.torsoAngleDeg > c.uprightAngleDeg) {
      return ['SITTING', `Bending forward${cd}.`];
    }
    if (poseRate >= c.walkingVelocityThreshold) {
      return ['MOVING', `Walking / running${cd}.`];
    }
    return ['NORMAL', `Upright normal posture${cd}.`];
  }
}

export class HitDetector {
  constructor(config = {}) {
    this.config = { ...DEFAULT_HIT_CONFIG, ...config };
    this.nextTrackId = 1;
    this.tracks = new Map();
    this.alarmActive = false;
    this.cooldownUntil = 0;
  }

  setEnabled(val) {
    this.config.enabled = Boolean(val);
    if (!this.config.enabled) this.alarmActive = false;
  }

  setSensitivity(val) {
    this.config.sensitivity = clamp(val, 0.4, 2.0);
  }

  setCooldown(sec) {
    this.config.cooldownSeconds = Math.max(1.0, sec);
  }

  dismissAlarm(now) {
    if (this.alarmActive) {
      this.alarmActive = false;
      this.cooldownUntil = now + this.config.cooldownSeconds;
    }
  }

  update(observations, timestamp, minVis = 0.4) {
    const cooldownRemaining = Math.max(0, this.cooldownUntil - timestamp);
    this.pruneTracks(timestamp);

    if (!this.config.enabled) {
      return {
        timestamp,
        peopleCount: observations.length,
        hitDetected: false,
        newlyTriggered: false,
        hitScore: 0,
        cooldownRemaining,
        wristVelocity: 0,
        reason: 'Hit detection disabled.',
      };
    }

    const snapshots = [];
    for (const obs of observations) {
      const snap = this.buildSnapshot(obs, timestamp, minVis);
      if (snap) snapshots.push(snap);
    }

    const assignedIds = this.assignTracks(snapshots);
    if (assignedIds.length < 2) {
      return {
        timestamp,
        peopleCount: assignedIds.length,
        hitDetected: this.alarmActive,
        newlyTriggered: false,
        hitScore: 0,
        cooldownRemaining,
        wristVelocity: 0,
        reason: 'Need 2+ people in view for hit detection.',
      };
    }

    let bestScore = 0;
    let bestWristVel = 0;
    for (const sId of assignedIds) {
      for (const tId of assignedIds) {
        if (sId === tId) continue;
        const res = this.evaluatePair(sId, tId, timestamp);
        if (res && res[0] > bestScore) {
          [bestScore, bestWristVel] = res;
        }
      }
    }

    let newlyTriggered = false;
    let reason = 'No hit detected.';
    if (this.alarmActive) {
      reason = 'Hit/impact alarm active.';
    } else if (cooldownRemaining <= 0 && bestScore >= this.config.hitScoreThreshold) {
      this.alarmActive = true;
      newlyTriggered = true;
      reason = `POSSIBLE HIT DETECTED (score=${bestScore.toFixed(1)}, wrist_v=${bestWristVel.toFixed(2)}/s)`;
    }

    return {
      timestamp,
      peopleCount: assignedIds.length,
      hitDetected: this.alarmActive,
      newlyTriggered,
      hitScore: Math.round(bestScore * 10) / 10,
      cooldownRemaining: Math.round(cooldownRemaining * 10) / 10,
      wristVelocity: Math.round(bestWristVel * 1000) / 1000,
      reason,
    };
  }

  buildSnapshot(obs, timestamp, minVis) {
    if (!obs.detected) return null;
    const sh = midpoint(obs, 'left_shoulder', 'right_shoulder', minVis * 0.8);
    const hp = midpoint(obs, 'left_hip', 'right_hip', minVis * 0.8);
    const nosePt = obs.landmarks.nose;
    const nose = nosePt && nosePt.visibility >= minVis * 0.7 ? [nosePt.x, nosePt.y] : null;
    let center;
    let torso = 0.18;
    if (sh && hp) {
      center = [(sh[0] + hp[0]) * 0.5, (sh[1] + hp[1]) * 0.5];
      torso = Math.hypot(sh[0] - hp[0], sh[1] - hp[1]);
    } else if (sh) {
      center = sh;
    } else if (nose) {
      center = nose;
    } else {
      return null;
    }
    const lw = obs.landmarks.left_wrist;
    const rw = obs.landmarks.right_wrist;
    return {
      timestamp,
      center,
      torsoSize: Math.max(0.1, torso),
      nose,
      shoulderMid: sh,
      hipMid: hp,
      leftWrist: lw && lw.visibility >= minVis * 0.7 ? [lw.x, lw.y] : null,
      rightWrist: rw && rw.visibility >= minVis * 0.7 ? [rw.x, rw.y] : null,
    };
  }

  assignTracks(snapshots) {
    const assigned = [];
    const used = new Set();
    for (const snap of snapshots) {
      let bestTid = null;
      let bestDist = 0.25;
      for (const [tid, hist] of this.tracks.entries()) {
        if (used.has(tid) || hist.length === 0) continue;
        const last = hist[hist.length - 1];
        const d = Math.hypot(snap.center[0] - last.center[0], snap.center[1] - last.center[1]);
        if (d < bestDist) {
          bestDist = d;
          bestTid = tid;
        }
      }
      if (bestTid === null) {
        bestTid = this.nextTrackId++;
        this.tracks.set(bestTid, []);
      }
      used.add(bestTid);
      this.tracks.get(bestTid).push(snap);
      assigned.push(bestTid);
    }
    return assigned;
  }

  pruneTracks(now) {
    const cutoff = now - this.config.historySeconds;
    for (const [tid, hist] of this.tracks.entries()) {
      while (hist.length > 0 && hist[0].timestamp < cutoff) hist.shift();
      if (hist.length === 0) this.tracks.delete(tid);
    }
  }

  getPrev(tid, now, minDt = 0.12) {
    const hist = this.tracks.get(tid);
    if (!hist || hist.length < 2) return null;
    for (let i = hist.length - 2; i >= 0; i--) {
      if (now - hist[i].timestamp >= minDt) return hist[i];
    }
    return null;
  }

  evaluatePair(strikerId, targetId, timestamp) {
    const sHist = this.tracks.get(strikerId);
    const tHist = this.tracks.get(targetId);
    const sCurr = sHist[sHist.length - 1];
    const tCurr = tHist[tHist.length - 1];
    const sPrev = this.getPrev(strikerId, timestamp, 0.12);
    const tPrev = this.getPrev(targetId, timestamp, 0.12);
    if (!sPrev) return null;
    const dtS = timestamp - sPrev.timestamp;
    if (dtS <= 0.03) return null;
    const targetPoints = [tCurr.nose, tCurr.shoulderMid, tCurr.hipMid, tCurr.center].filter(Boolean);
    if (targetPoints.length === 0) return null;

    const contactRadius = Math.max(0.14, this.config.contactDistanceFactor * tCurr.torsoSize);
    let bestWristVel = 0;
    let bestDist = 1;
    let approaching = false;

    for (const key of ['leftWrist', 'rightWrist']) {
      const wCurr = sCurr[key];
      const wPrev = sPrev[key];
      if (!wCurr || !wPrev) continue;
      const vel = Math.hypot(wCurr[0] - wPrev[0], wCurr[1] - wPrev[1]) / dtS;
      const minDCurr = Math.min(...targetPoints.map((tp) => Math.hypot(wCurr[0] - tp[0], wCurr[1] - tp[1])));
      const minDPrev = Math.min(...targetPoints.map((tp) => Math.hypot(wPrev[0] - tp[0], wPrev[1] - tp[1])));
      const closingVel = (minDPrev - minDCurr) / dtS;
      if (minDCurr <= contactRadius && closingVel >= this.config.minClosingSpeed) {
        if (vel > bestWristVel) {
          bestWristVel = vel;
          bestDist = minDCurr;
          approaching = true;
        }
      }
    }
    if (!approaching) return null;

    const minSpeedGate = this.config.minStrikeWristVelocity / Math.max(0.5, this.config.sensitivity);
    if (bestWristVel < minSpeedGate) return null;

    let recoilVel = 0;
    if (tPrev) {
      const dtT = timestamp - tPrev.timestamp;
      if (dtT > 0.03) {
        if (tCurr.nose && tPrev.nose) {
          recoilVel = Math.max(recoilVel, Math.hypot(tCurr.nose[0] - tPrev.nose[0], tCurr.nose[1] - tPrev.nose[1]) / dtT);
        }
        if (tCurr.shoulderMid && tPrev.shoulderMid) {
          recoilVel = Math.max(recoilVel, Math.hypot(tCurr.shoulderMid[0] - tPrev.shoulderMid[0], tCurr.shoulderMid[1] - tPrev.shoulderMid[1]) / dtT);
        }
      }
    }

    const c = this.config;
    const sSpeed = Math.min(1, bestWristVel / Math.max(1e-5, c.strikeWristVelocity)) * c.weightWristSpeed;
    const sProx = Math.max(0, 1 - bestDist / Math.max(1e-5, contactRadius)) * c.weightProximity;
    const sRecoil = Math.min(1, recoilVel / Math.max(1e-5, c.recoilVelocityThreshold)) * c.weightTargetRecoil;
    return [clamp((sSpeed + sProx + sRecoil) * c.sensitivity, 0, 100), bestWristVel];
  }
}
