"""Day 23 · AV · các hàm bạn viết (TODO 1-7, bonus ORU).

``tracker.py`` (given) gọi các hàm này trong vòng lặp tracking-by-detection: predict → cost
Mahalanobis có gate → gán → update → vòng đời. Chạy test từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước
* Trạng thái mỗi track (hệ world, m và m/s): ``x = [px, py, vx, vy]``.
* Phép đo LiDAR (đã đổi sang hệ world): ``z = [px, py]``, nên ``H = [[1,0,0,0],[0,1,0,0]]``.
* Cost càng nhỏ càng giống; ``INF_COST`` = bị gate loại.
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6
H_POS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

__all__ = ["kf_predict", "kf_update", "mahalanobis_cost", "associate", "lifecycle_step", "two_stage_associate",
           "nis_check", "CHI2_95", "oru_reupdate", "INF_COST", "H_POS"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái ``x = [p (n), v (n)]``. ``p' = p + v dt``, ``v' = v`` cộng một gia tốc trắng
    chưa biết, độ lệch chuẩn ``sigma_a`` mỗi trục (discrete white-noise acceleration):

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,). P: (2n, 2n). dt: s. sigma_a: số hoặc (n,) (m/s^2).

    Returns:
        ``(x_pred, P_pred)`` (mảng mới, không sửa đầu vào).
    """
    # >>> TODO 1
    x, P = np.asarray(x, float), np.asarray(P, float)
    n = x.size // 2
    eye = np.eye(n)
    F = np.block([[eye, dt * eye], [np.zeros((n, n)), eye]])
    G = np.vstack((0.5 * dt ** 2 * eye, dt * eye))
    variance = np.broadcast_to(np.asarray(sigma_a, float), (n,)) ** 2
    Q = (G * variance) @ G.T
    return F @ x, F @ P @ F.T + Q
    # <<< TODO 1


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H=H_POS):
    """Bước update: trộn dự đoán và phép đo theo độ bất định.

    * ``y = z - H x``, ``S = H P H^T + R``, ``K = P H^T S^-1``, ``x' = x + K y``
    * Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T``
    * ``NIS = y^T S^-1 y`` (bộ lọc trung thực: trung bình ≈ số chiều của z = 2)

    Returns:
        ``(x_new, P_new, nis)``.
    """
    # >>> TODO 2
    x, P = np.asarray(x, float), np.asarray(P, float)
    H, R = np.asarray(H, float), np.asarray(R, float)
    y = np.asarray(z, float) - H @ x
    S = H @ P @ H.T + R
    # Solve the innovation system instead of forming its inverse.
    K = np.linalg.solve(S, (P @ H.T).T).T
    A = np.eye(x.size) - K @ H
    covariance = A @ P @ A.T + K @ R @ K.T
    return x + K @ y, covariance, float(y @ np.linalg.solve(S, y))
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def mahalanobis_cost(xs, Ps, zs, Rs, gate=9.21, H=H_POS):
    """Ma trận khoảng cách Mahalanobis bình phương ``d2[i, j] = y^T S^-1 y`` có gate χ².

    Với track ``i`` (dự đoán ``xs[i]``, ``Ps[i]``) và detection ``j`` (``zs[j]``, ``Rs[j]``):
    ``y = z_j - H x_i``, ``S = H P_i H^T + R_j``. Cặp có ``d2 > gate`` nhận ``INF_COST``.
    ``gate = 9.21`` là phân vị 99 % của χ² 2 bậc tự do: một detection đúng của track này rơi
    ngoài gate chỉ 1 % số lần, nếu bộ lọc trung thực.

    Args:
        xs: (T, 4). Ps: (T, 4, 4). zs: (D, 2). Rs: (D, 2, 2).

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    xs, Ps = np.asarray(xs, float), np.asarray(Ps, float)
    zs, Rs = np.asarray(zs, float), np.asarray(Rs, float)
    if len(xs) == 0 or len(zs) == 0:
        return np.zeros((len(xs), len(zs)))
    residual = zs[None, :, :] - (xs @ H.T)[:, None, :]
    innovation = (H @ Ps @ H.T)[:, None, :, :] + Rs[None, :, :, :]
    solved = np.linalg.solve(innovation, residual[..., None])[..., 0]
    distance = np.sum(residual * solved, axis=-1)
    return np.where(distance <= gate, distance, INF_COST)
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột của nó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép.

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``; ``matches`` là list ``(row, col)`` tăng
        dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    cost = np.asarray(cost, float)
    nr, nc = cost.shape
    gated = np.where(np.isfinite(cost) & (cost <= max_cost), cost, INF_COST)
    matches = []
    if nr and nc:
        if method == "hungarian":
            rows, cols = linear_sum_assignment(gated)
            matches = [(int(r), int(c)) for r, c in zip(rows, cols)
                       if np.isfinite(cost[r, c]) and cost[r, c] <= max_cost]
        elif method == "greedy":
            remaining = gated.copy()
            for _ in range(min(nr, nc)):
                r, c = np.unravel_index(np.argmin(remaining), remaining.shape)
                if remaining[r, c] == INF_COST:
                    break
                matches.append((int(r), int(c)))
                remaining[r, :] = INF_COST
                remaining[:, c] = INF_COST
        else:
            raise ValueError(f"Unknown association method: {method}")
    matches.sort()
    used_rows, used_cols = {r for r, _ in matches}, {c for _, c in matches}
    return matches, [r for r in range(nr) if r not in used_rows], [c for c in range(nc) if c not in used_cols]
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=10):
    """Cập nhật vòng đời một track sau một khung (sửa tại chỗ, trả lại ``track``).

    ``state`` ∈ {"tentative", "confirmed", "deleted"}; ``hits``; ``time_since_update``.

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; "tentative" đủ ``n_init`` lần → "confirmed".
    * Không được ghép: ``time_since_update += 1``; "tentative" bị xoá ngay;
      "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    # >>> TODO 5
    if track["state"] == "deleted":
        return track
    if matched:
        track["hits"] += 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"
    else:
        track["time_since_update"] += 1
        if track["state"] == "tentative" or track["time_since_update"] > max_age:
            track["state"] = "deleted"
    return track
    # <<< TODO 5


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.5, low=0.1, method="hungarian",
                        gate_1=9.21, gate_2=5.99):
    """Ghép hai tầng kiểu ByteTrack.

    1. Mọi track trong ``track_idx`` với detection ``score >= high`` (gate ``gate_1``).
    2. Track còn lại với detection ``low <= score < high`` (gate chặt hơn ``gate_2``,
       5.99 = χ² 95 %, 2 bậc tự do).
    3. Detection điểm thấp không được ghép thì bỏ.

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc.
    """
    # >>> TODO 6
    tracks = list(track_idx)
    scores = np.asarray(det_scores)
    high_dets = np.flatnonzero(scores >= high).tolist()
    low_dets = np.flatnonzero((scores >= low) & (scores < high)).tolist()
    first, free_tracks, free_high = associate(cost_fn(tracks, high_dets), method, gate_1)
    matches = [(tracks[r], high_dets[c]) for r, c in first]
    remaining = [tracks[r] for r in free_tracks]
    second, free_tracks, _ = associate(cost_fn(remaining, low_dets), method, gate_2)
    matches += [(remaining[r], low_dets[c]) for r, c in second]
    return sorted(matches), [remaining[r] for r in free_tracks], [high_dets[c] for c in free_high]
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
CHI2_95 = {1: (0.000982, 5.024), 2: (0.0506, 7.378), 3: (0.216, 9.348), 4: (0.484, 11.143)}
"""Hai đầu của khoảng 95 % (phân vị 2.5 % và 97.5 %) của χ² theo số bậc tự do (given)."""


def nis_check(nis, dof=2):
    """Bộ lọc có nhất quán không? Tóm tắt các giá trị NIS của mọi lần update.

    Nếu nhiễu thật đúng như ``Q``, ``R`` bộ lọc giả định (và mỗi phép đo được ghép đúng vật), mỗi NIS là
    một mẫu χ² với ``dof`` bậc tự do: trung bình ≈ ``dof`` và khoảng 95 % số mẫu nằm trong ``CHI2_95[dof]``.
    Trong tracker, NIS chỉ tính trên các cặp **đã qua gate và được ghép**, nên hơi lệch thấp (gate 9.21
    cắt đuôi: trung bình còn ≈ 1.9 thay vì 2) và ghép nhầm làm nó lệch cao. Vì vậy ngưỡng kết luận
    rộng ±20 %. ``dof`` nhận 1–4. ``frac_in_95`` của mảng rỗng là nan.

    Returns:
        dict ``mean``, ``frac_in_95`` (tỉ lệ mẫu trong khoảng 95 %), ``verdict``:
        ``"overconfident"`` nếu ``mean > 1.2 * dof`` (bộ lọc tự tin hơn thực tế: Q hoặc R quá nhỏ),
        ``"underconfident"`` nếu ``mean < 0.8 * dof`` (quá thận trọng: Q hoặc R quá lớn),
        còn lại ``"consistent"``. Mảng rỗng: ``mean`` = nan, ``verdict`` = ``"no data"``.
    """
    # >>> TODO 7
    lower, upper = CHI2_95[dof]
    values = np.asarray(nis, float)
    if values.size == 0:
        return {"mean": float("nan"), "frac_in_95": float("nan"), "verdict": "no data"}
    mean = float(np.mean(values))
    verdict = "overconfident" if mean > 1.2 * dof else "underconfident" if mean < 0.8 * dof else "consistent"
    return {"mean": mean, "frac_in_95": float(np.mean((values >= lower) & (values <= upper))), "verdict": verdict}
    # <<< TODO 7


# ============================================================================= BONUS (không bắt buộc)
def oru_reupdate(x_last, P_last, z_last, z_new, gap, dt, sigma_a, R, H=H_POS):
    """BONUS · Observation-centric re-update (OC-SORT): sửa trạng thái sau một quãng bị che.

    Bật bằng ``Config(oru=True)``. Đo xem nó có giúp trong kịch bản này không, đừng giả định.

    Track mất phép đo ``gap`` bước (từ lúc ghép lần cuối với ``z_last`` tới bây giờ, ghép với
    ``z_new``). Trong quãng đó bộ lọc chỉ predict, nên vận tốc cũ trôi đi. ORU quay lại trạng
    thái đã lưu ngay sau lần update cuối (``x_last``, ``P_last``) và chạy lại ``gap`` bước,
    mỗi bước predict rồi update với một **phép đo ảo** nằm trên đoạn thẳng từ ``z_last`` tới
    ``z_new``: ``z_i = z_last + (z_new - z_last) * i / gap`` với ``i = 1..gap`` (bước cuối chính
    là ``z_new``). Dùng ``R`` cho mọi bước.

    Returns:
        ``(x, P)`` sau bước cuối.
    """
    # >>> BONUS
    x, P = np.array(x_last, float, copy=True), np.array(P_last, float, copy=True)
    z_last, z_new = np.asarray(z_last, float), np.asarray(z_new, float)
    for i in range(1, gap + 1):
        x, P = kf_predict(x, P, dt, sigma_a)
        virtual_z = z_last + (z_new - z_last) * i / gap
        x, P, _ = kf_update(x, P, virtual_z, R, H)
    return x, P
    # <<< BONUS
