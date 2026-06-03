def event_time_seconds(event_time, session_seconds):
    event_time = float(event_time)
    if 0.0 <= event_time <= 1.0:
        return session_seconds * event_time
    return event_time


def periodic_jump_schedule(start, step, deltas, count):
    return tuple({"time": round(start + (step * index), 3), "delta": deltas[index % len(deltas)]} for index in range(count))


DEFAULT_FUNDAMENTAL_JUMPS = periodic_jump_schedule(start=0.04, step=0.03, deltas=(4, -3, 5, -4, 3, -5), count=30)

def compose_jump_schedule(*event_groups):
    jump_events = []
    for event_group in event_groups:
        for event in event_group:
            jump_events.append({"time": event["time"], "delta": event["delta"]})
    return sorted(jump_events, key=lambda event: event["time"])


def lagged_fundamental_offset(order_time,
                              session_seconds,
                              jump_events,
                              response_delay,
                              response_horizon,
                              pass_through):
    offset = 0.0
    for event in jump_events:
        jump_time = event_time_seconds(event["time"], session_seconds)
        elapsed = float(order_time) - jump_time - float(response_delay)
        if elapsed <= 0.0:
            continue

        if response_horizon <= 0.0:
            ramp = 1.0
        else:
            ramp = min(1.0, elapsed / float(response_horizon))

        offset += float(pass_through) * float(event["delta"]) * ramp

    return offset


def build_value_linked_order_schedule(session_seconds,
                                      order_interval,
                                      jump_events,
                                      supply_range=(75, 110),
                                      demand_range=(125, 90),
                                      response_delay=30.0,
                                      response_horizon=180.0,
                                      pass_through=1.0):
    offset_spec = (lagged_fundamental_offset, (session_seconds, tuple(jump_events), response_delay, response_horizon, pass_through))

    return {"sup": [{"from": 0.0, "to": session_seconds, "ranges": [(supply_range[0], supply_range[1], offset_spec)], "stepmode": "random"}], "dem": [{"from": 0.0, "to": session_seconds, "ranges": [(demand_range[0], demand_range[1], offset_spec)], "stepmode": "random"}], "interval": order_interval, "timemode": "random-arrivals"}
