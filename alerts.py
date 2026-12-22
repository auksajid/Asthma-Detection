"""Risk tiers and cooldown (Fig. 2a). Returns actions; it never sends anything itself."""

TIERS = [("low", ["ehr_log"]),
         ("elevated", ["patient_push", "vibration", "ehr_log"]),
         ("high", ["clinician_portal_alert", "attach_explanation", "ehr_log"]),
         ("critical", ["sms_patient", "call_clinician", "ehr_log",
                       "escalate_if_unacknowledged"])]


def tier_of(risk, thresholds):
    if risk < thresholds[0]:
        return 0
    if risk < thresholds[1]:
        return 1
    return 2 if risk <= thresholds[2] else 3


class AlertManager:
    def __init__(self, thresholds, cooldown_s):
        self.thresholds, self.cooldown = thresholds, cooldown_s
        self.last = {}

    def update(self, patient, risk, time_s):
        tier = tier_of(risk, self.thresholds)
        name, actions = TIERS[tier]
        previous = self.last.get((patient, tier))
        # cooldown is per tier, so escalation to a higher tier is never suppressed
        if tier > 0 and previous is not None and time_s - previous < self.cooldown:
            actions = ["ehr_log"]
        else:
            self.last[(patient, tier)] = time_s
        return {"patient": patient, "time_s": time_s, "risk": round(float(risk), 4),
                "tier": name, "actions": actions}
