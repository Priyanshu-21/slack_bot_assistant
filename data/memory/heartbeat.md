# Scheduled Tasks (Heartbeat/Cron)

*Defines recurring tasks the agent should execute on a schedule.*
*The heartbeat system checks this file periodically and runs due tasks.*

---

## Format for Adding Schedules

```
### Schedule: [Name]
- **Name**: Descriptive name for the schedule
- **Cron**: Time specification (e.g., "09:00 UTC daily", "every 4 hours")
- **Action**: What the agent should do when triggered
- **Channel**: Target Slack channel for output (optional)
- **Enabled**: true/false
```

---

*No schedules configured yet. Ask the agent to set up recurring tasks.*
