"""Tư thế ngồi từ keypoint – chép nguyên is_seated + _tilt từ repo ppe_detect (src/person.py, commit ef468fa, session pose).

Dùng cho luật người lái (core.py): box người >= 70% trong box xe VÀ chân cao hơn đáy xe > 25% chiều cao xe VÀ
is_seated(...) is not False (trong cabin thường không thấy hông / gối -> None, vẫn tính là người lái).
"""
import numpy as np

# COCO 17 keypoint
L_SH, R_SH, L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 5, 6, 11, 12, 13, 14, 15, 16


def _tilt(a, b):
    """Do nghieng doan a -> b so voi phuong dung (0 = dung thang, 90 = nam ngang); None neu qua ngan."""
    dx, dy = b - a
    return float(np.degrees(np.arctan2(abs(dx), abs(dy)))) if abs(dx) + abs(dy) > 1 else None


def is_seated(kp, kc, conf=0.5, thigh_angle=45.0, knee_max=120.0, short_thigh=0.5, stand_angle=30.0):
    """Tu the NGOI tu 17 keypoint COCO cua 1 nguoi (kp [17,2] pixel, kc [17] conf). -> True / False / None.

    Moi ben (trai/phai) can hong + goi conf >= `conf`:
      dui ngang   : doan hong -> goi nghieng > thigh_angle do so voi phuong dung (ngoi nhin ngang);
      dui ngan    : |hong -> goi| < short_thigh x |vai -> hong| va goi thap hon hong (ngoi quay ve camera: dui bi co);
      goi gap     : co co chan thi goc hong-goi-co chan <= knee_max (khong co co chan - vd bi cabin che - van chap nhan).
    True  = co 1 ben (dui ngang hoac dui ngan) va goi gap, than khong nam (vai -> hong nghieng < 45 do).
    False = moi ben thay duoc deu dui dung (< stand_angle) va khong co ben nao ngoi; hoac than nam (nga).
    None  = khong du keypoint (thieu hong/goi ca 2 ben: nguoi trong cabin thuong chi thay dau-vai) -> de luat khac quyet.
    Luu y: ngoi xom / quy cung co dui ngang + goi gap -> True; luat nguoi lai can them dieu kien box trong xe."""
    kp, kc = np.asarray(kp, float), np.asarray(kc, float)
    ok = kc >= conf
    sh = kp[[L_SH, R_SH]][ok[[L_SH, R_SH]]]
    hp = kp[[L_HIP, R_HIP]][ok[[L_HIP, R_HIP]]]
    torso = None
    if len(sh) and len(hp):
        torso = float(np.linalg.norm(hp.mean(0) - sh.mean(0)))
        t = _tilt(sh.mean(0), hp.mean(0))
        if t is not None and t > 45:  # than nam ngang: nga / nam, khong phai ngoi
            return False
    seen = seated = 0
    for hip, kne, ank in ((L_HIP, L_KNE, L_ANK), (R_HIP, R_KNE, R_ANK)):
        if not (ok[hip] and ok[kne]):
            continue
        seen += 1
        th = _tilt(kp[hip], kp[kne])
        if th is None:
            continue
        ln = float(np.linalg.norm(kp[kne] - kp[hip]))
        flat = th > thigh_angle
        short = torso is not None and torso > 1 and ln < short_thigh * torso and kp[kne][1] > kp[hip][1]
        bent = True
        if ok[ank]:
            u, v = kp[hip] - kp[kne], kp[ank] - kp[kne]
            cosang = float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6))
            bent = float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))) <= knee_max
        if (flat or short) and bent:
            seated += 1
        elif th >= stand_angle and not ok[ank]:
            seen -= 1  # dui hoi nghieng, khong thay co chan: khong du can cu cho ben nay
    if seated:
        return True
    return False if seen else None


def seated(kpts, conf=0.5):
    """kpts [17, 3] (x, y, conf) như Engine dùng -> True / False / None."""
    k = np.asarray(kpts, float)
    return is_seated(k[:, :2], k[:, 2], conf=conf)
