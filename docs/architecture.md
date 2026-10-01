# Architecture

The simulator adapter exposes `image = env.get_view(view_id)` and available `view_ids`. Images are BGR arrays at this boundary. The vision adapter exposes `prediction, confidence, uncertainty = vision.predict(image)` and `visual_embedding = vision.encode(image)`. The policy exposes `next_view = policy.select(visual_embedding, uncertainty, view_history)`; it must return an available, unvisited viewpoint. The controller owns the observation budget and stopping rules.

The controller makes an inspection decision when uncertainty is at or below the configured threshold. Otherwise it requests another viewpoint while observations remain. If uncertainty is still high when the budget is exhausted, it returns a human fallback. The controller also falls back if no valid viewpoint remains.

`simulation/`, `vision/`, and `policy/` are replaceable adapters. `integration/` wires them together. `evaluation/` contains metrics and baseline entry points. `configs/` records experimental settings. No simulator-specific API is part of the shared interface.
