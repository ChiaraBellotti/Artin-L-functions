#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import mpmath as mp
import numpy as np

# ---------------------------------------------------------------------------
# 0. Candidate selection
# ---------------------------------------------------------------------------
CANDIDATES = {
    "fixed_C1_balanced": {
        "d": "0.722382",
        "a1": "1.074223",
        "a2": "0.925936",
        "a3": "0.327241",
        "a4": "-0.138682",
        "gamma_u_cert": "0.316",
        "gamma_l_cert": "-0.251",
        "polar_target": "2.001",
    },
    "raw_search_balanced": {
        "d": "0.7062261746",
        "a1": "1.0823207684",
        "a2": "0.9197743095",
        "a3": "0.2725360153",
        "a4": "-0.3065635706",
        "gamma_u_cert": "0.321",
        "gamma_l_cert": "-0.251",
        "polar_target": "2.001",
    },
}

ACTIVE_CANDIDATE = "fixed_C1_balanced"

# ---------------------------------------------------------------------------
# 1. Global numerical settings
# ---------------------------------------------------------------------------
mp.mp.dps = 50
mp.iv.dps = 70

# Kernel certificate
KERNEL_EPS0 = mp.mpf("1e-9")
KERNEL_TAIL_T0 = mp.mpf("50")
KERNEL_MAX_DEPTH = 80
KERNEL_MIN_WIDTH = mp.mpf("1e-32")

# Euler certificate
P_MAX = 10000
M_MAX = 8
PHI_GRID = 4096
TAIL_M_MAX = 20
ROUNDING_MARGIN = 1e-12
PRINT_EVERY = 250

# Gamma verification
GAMMA_SHIFT = 25
GAMMA_NTERMS = 8
GAMMA_SCAN_TMAX = 100
GAMMA_SCAN_POINTS = 160

# Polar certificate
POLAR_FINITE_TMAX = mp.mpf("50")
POLAR_MAX_DEPTH = 70

# ---------------------------------------------------------------------------
# 2. Parameter container
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Params:
    d: mp.mpf
    a1: mp.mpf
    a2: mp.mpf
    a3: mp.mpf
    a4: mp.mpf
    gamma_u_cert: mp.mpf
    gamma_l_cert: mp.mpf
    polar_target: mp.mpf


def load_params(name: str) -> Params:
    if name not in CANDIDATES:
        raise KeyError(f"Unknown candidate {name!r}")
    c = CANDIDATES[name]
    return Params(
        d=mp.mpf(c["d"]),
        a1=mp.mpf(c["a1"]),
        a2=mp.mpf(c["a2"]),
        a3=mp.mpf(c["a3"]),
        a4=mp.mpf(c["a4"]),
        gamma_u_cert=mp.mpf(c["gamma_u_cert"]),
        gamma_l_cert=mp.mpf(c["gamma_l_cert"]),
        polar_target=mp.mpf(c["polar_target"]),
    )


P = load_params(ACTIVE_CANDIDATE)

# ---------------------------------------------------------------------------
# 3. Common interval helpers
# ---------------------------------------------------------------------------
def iv_const(x):
    y = mp.mpf(str(x))
    return mp.iv.mpf([y, y])


def iv_upper(x) -> mp.mpf:
    return mp.mpf(x.b)


def iv_lower(x) -> mp.mpf:
    return mp.mpf(x.a)


def iv_atan(x):
    
    return mp.iv.atan2(x, mp.iv.mpf([1, 1]))


# ===========================================================================
# PART A. KERNEL CERTIFICATE
# ===========================================================================
@dataclass
class KernelStats:
    nodes: int = 0
    accepted_by_value: int = 0
    accepted_by_monotonicity: int = 0
    max_depth: int = 0
    failures: list = field(default_factory=list)


def kernel_data(lo, hi, p=P):
    iv = mp.iv
    d = iv_const(p.d)
    a1 = iv_const(p.a1)
    a2 = iv_const(p.a2)
    a3 = iv_const(p.a3)
    a4 = iv_const(p.a4)
    b = iv_const(mp.mpf("0.5"))
    t = iv.mpf([mp.mpf(str(lo)), mp.mpf(str(hi))])
    u = d + b
    v = d - b
    U = 2*d + b
    V = 2*d - b
    return iv, d, a1, a2, a3, a4, t, u, v, U, V


def kernel_h_interval(lo, hi, p=P):
    iv, d, a1, a2, a3, a4, t, u, v, U, V = kernel_data(lo, hi, p)
    f = 2*iv_atan(u/t) + 2*iv_atan(v/t) - iv_atan(U/t) - iv_atan(V/t)
    denu = u*u + t*t
    denv = v*v + t*t
    K1 = u/denu + v/denv
    K2 = (u*u - t*t)/(denu**2) + (v*v - t*t)/(denv**2)
    K3 = 2*u*t/(denu**2) + 2*v*t/(denv**2)
    K4 = (3*u*u*t - t**3)/(denu**3) + (3*v*v*t - t**3)/(denv**3)
    majorant = d*a1*K1 + d*d*a2*K2 + a3*K3 + d**3*a4*K4
    return f - mp.iv.pi/4 * majorant


def kernel_hprime_interval(lo, hi, p=P):
    iv, d, a1, a2, a3, a4, t, u, v, U, V = kernel_data(lo, hi, p)
    denu = u*u + t*t
    denv = v*v + t*t
    denU = U*U + t*t
    denV = V*V + t*t

    fp = U/denU + V/denV - 2*u/denu - 2*v/denv
    minus_majorant_prime = (
        d*a1*(2*u*t/(denu**2) + 2*v*t/(denv**2))
        + d*d*a2*(2*t*(3*u*u-t*t)/(denu**3)
                  + 2*t*(3*v*v-t*t)/(denv**3))
        - a3*(2*u*(u*u-3*t*t)/(denu**3)
              + 2*v*(v*v-3*t*t)/(denv**3))
        - d**3*a4*(3*(u**4-6*u*u*t*t+t**4)/(denu**4)
                   + 3*(v**4-6*v*v*t*t+t**4)/(denv**4))
    )
    return fp + mp.iv.pi/4 * minus_majorant_prime


def kernel_h_point_upper(t, p=P):
    return iv_upper(kernel_h_interval(t, t, p))


def prove_kernel_interval(lo, hi, p=P, depth=0, stats=None):
    if stats is None:
        stats = KernelStats()
    stats.nodes += 1
    stats.max_depth = max(stats.max_depth, depth)

    hv = kernel_h_interval(lo, hi, p)
    if iv_upper(hv) <= 0:
        stats.accepted_by_value += 1
        return True, stats

    hp = kernel_hprime_interval(lo, hi, p)
    if iv_lower(hp) >= 0 or iv_upper(hp) <= 0:
        if max(kernel_h_point_upper(lo, p), kernel_h_point_upper(hi, p)) <= 0:
            stats.accepted_by_monotonicity += 1
            return True, stats

    lo = mp.mpf(str(lo))
    hi = mp.mpf(str(hi))
    if depth >= KERNEL_MAX_DEPTH or abs(hi-lo) <= KERNEL_MIN_WIDTH:
        stats.failures.append((lo, hi, hv, hp))
        return False, stats

    mid = (lo+hi)/2
    ok, stats = prove_kernel_interval(lo, mid, p, depth+1, stats)
    if not ok:
        return False, stats
    return prove_kernel_interval(mid, hi, p, depth+1, stats)


def kernel_t0_value(p=P):
    
    return mp.pi - mp.pi/4*(2*p.a1 + 2*p.a2)


def kernel_tail_bound(p=P, T0=KERNEL_TAIL_T0):
    d, a1, a2, a3, a4 = p.d, p.a1, p.a2, p.a3, p.a4
    u = d+mp.mpf("0.5")
    v = d-mp.mpf("0.5")
    U = 2*d+mp.mpf("0.5")
    V = 2*d-mp.mpf("0.5")
    C = max(u, v, U, V)
    S3 = 2*u**3 + 2*v**3 + U**3 + V**3
    L2 = 2*d**2*(a1/(1+C**2/T0**2)-a2)
    L3 = 4*d*abs(a3) + 2*d**3*abs(a4)*(1+3*C**2/T0**2)
    bound = S3/(3*T0**3) - mp.pi/4*(L2/T0**2-L3/T0**3)
    return bound


def certify_kernel(p=P):
    print("\n[A] Kernel admissibility certificate")
    print("------------------------------------")
    c1 = p.d*p.a1/4
    print(f"C1 = {mp.nstr(c1, 30)}")
    if not (p.d > mp.mpf("0.5") and p.a1 >= p.a2 and c1 < mp.mpf("0.194")):
        raise RuntimeError("Necessary side conditions failed")

    h0 = kernel_t0_value(p)
    print("t -> 0+ upper edge =", mp.nstr(h0, 25))
    if h0 > 0:
        raise RuntimeError("Kernel t=0 edge failed")

    zpos = kernel_h_interval(mp.mpf("1e-50"), KERNEL_EPS0, p)
    zneg = kernel_h_interval(-KERNEL_EPS0, -mp.mpf("1e-50"), p)
    print("near-zero positive upper =", mp.nstr(iv_upper(zpos), 20))
    print("near-zero negative upper =", mp.nstr(iv_upper(zneg), 20))
    if iv_upper(zpos) > 0 or iv_upper(zneg) > 0:
        raise RuntimeError("Kernel near-zero interval failed")

    okp, sp = prove_kernel_interval(KERNEL_EPS0, KERNEL_TAIL_T0, p)
    okn, sn = prove_kernel_interval(-KERNEL_TAIL_T0, -KERNEL_EPS0, p)
    print(f"positive finite range: {okp}; nodes={sp.nodes}; depth={sp.max_depth}")
    print(f"negative finite range: {okn}; nodes={sn.nodes}; depth={sn.max_depth}")
    if not okp or not okn:
        failure = sp.failures[:1] if not okp else sn.failures[:1]
        raise RuntimeError(f"Kernel finite certificate failed: {failure}")

    tail = kernel_tail_bound(p)
    print("tail upper bound =", mp.nstr(tail, 25))
    if tail > 0:
        raise RuntimeError("Kernel tail certificate failed")
    print("KERNEL CERTIFICATE PASSED")
    return c1


# ===========================================================================
# PART B. SHARP EULER CERTIFICATE
# ===========================================================================
def sieve_primes(n: int) -> List[int]:
    if n < 2:
        return []
    sieve = bytearray(b"\x01")*(n+1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, int(n**0.5)+1):
        if sieve[p]:
            sieve[p*p:n+1:p] = b"\x00"*(((n-p*p)//p)+1)
    return [i for i in range(n+1) if sieve[i]]


def q_u_vec(q: float, phi: np.ndarray, p=P) -> np.ndarray:
    sigma1 = 0.5+float(p.d)
    sigma2 = 0.5+2*float(p.d)
    L = math.log(q)
    e = np.exp(1j*phi)
    w1 = q**(-sigma1)*e
    w2 = q**(-sigma2)*e
    A1 = np.imag(-np.log(1-w1))
    A2 = np.imag(-np.log(1-w2))
    B1 = -L*w1/(1-w1)
    B2 = L*L*w1/(1-w1)**2
    B3 = -L**3*w1*(1+w1)/(1-w1)**3
    return (
        (2/math.pi)*(2*A1-A2)
        + (float(p.d*p.a1)/2)*np.real(B1)
        - (float(p.d**2*p.a2)/2)*np.real(B2)
        + (float(p.a3)/2)*np.imag(B2)
        - (float(p.d**3*p.a4)/4)*np.imag(B3)
    )


def euler_derivative_bound(q: float, p=P) -> float:
    sigma1 = 0.5+float(p.d)
    sigma2 = 0.5+2*float(p.d)
    L = math.log(q)
    r = q**(-sigma1)
    r2 = q**(-sigma2)
    return (
        (2/math.pi)*(2*r/(1-r)+r2/(1-r2))
        + abs(float(p.d*p.a1)/2)*L*r/(1-r)**2
        + (abs(float(p.d**2*p.a2)/2)+abs(float(p.a3)/2))
          *L**2*r*(1+r)/(1-r)**3
        + abs(float(p.d**3*p.a4)/4)
          *L**3*r*(1+4*r+r*r)/(1-r)**4
    )


def certified_sup_phi(q: float, phi_grid: np.ndarray, mesh: float, p=P) -> float:
    # The grid-to-continuum error is bounded by ||q_u'||_infty * mesh/2.
    max_grid = float(np.max(q_u_vec(q, phi_grid, p))) + ROUNDING_MARGIN
    return max(0.0, max_grid + 0.5*mesh*euler_derivative_bound(q, p))


def M_abs(q: mp.mpf, p=P) -> mp.mpf:
    sigma1 = mp.mpf("0.5")+p.d
    sigma2 = mp.mpf("0.5")+2*p.d
    L = mp.log(q)
    r = q**(-sigma1)
    r2 = q**(-sigma2)
    return (
        (2/mp.pi)*(2*r/(1-r)+r2/(1-r2))
        + abs(p.d*p.a1/2)*L*r/(1-r)
        + (abs(p.d**2*p.a2/2)+abs(p.a3/2))*L**2*r/(1-r)**2
        + abs(p.d**3*p.a4/4)*L**3*r*(1+r)/(1-r)**3
    )


def M_amp(q: mp.mpf, p=P) -> mp.mpf:
    sigma1 = mp.mpf("0.5")+p.d
    sigma2 = mp.mpf("0.5")+2*p.d
    L = mp.log(q)
    r = q**(-sigma1)
    u = q**(-p.d)
    r2 = q**(-sigma2)

    C = -(p.d*p.a1/2)*L-(p.d**2*p.a2/2)*L**2
    S = (2/mp.pi)*(2-u)+(p.a3/2)*L**2+(p.d**3*p.a4/4)*L**3
    lead = r*mp.sqrt(C*C+S*S)

    rem = (2/mp.pi)*(2*r**2/(1-r)+r2**2/(1-r2))
    rem += abs(p.d*p.a1/2)*L*r**2/(1-r)
    rem += (abs(p.d**2*p.a2/2)+abs(p.a3/2))*L**2*r**2*(2-r)/(1-r)**2
    rem += abs(p.d**3*p.a4/4)*L**3*(r*(1+r)/(1-r)**3-r)
    return lead+rem


def prime_tail_m1(Pmax: int, p=P) -> mp.mpf:
    # Same explicit prime-counting tail majorant as in the companion Euler
    # certificate: pi(x) <= 1.25506 x/log x.
    A = mp.mpf("1.25506")
    Pm = mp.mpf(Pmax)
    return A*mp.quad(lambda x: M_amp(x, p)/mp.log(x), [Pm, mp.inf])


def prime_tail_m_ge_2(Pmax: int, p=P) -> mp.mpf:
    A = mp.mpf("1.25506")
    Pm = mp.mpf(Pmax)
    total = mp.mpf("0")
    for m in range(2, TAIL_M_MAX+1):
        value = A*mp.quad(lambda x, mm=m: M_abs(x**mm, p)/mp.log(x), [Pm, mp.inf])
        total += value
        if value < mp.mpf("1e-30"):
            break
    return total


def finite_prime_power_tail(prime: int, p=P) -> mp.mpf:
    total = mp.mpf("0")
    q = mp.mpf(prime)
    for m in range(M_MAX+1, 200):
        value = M_abs(q**m, p)
        total += value
        if value < mp.mpf("1e-40"):
            break
    return total


def certify_euler(p=P):
    print("\n[B] Sharp Euler-product certificate")
    print("-----------------------------------")
    primes = sieve_primes(P_MAX)
    phi = np.linspace(0.0, 2*math.pi, PHI_GRID, endpoint=False)
    mesh = 2*math.pi/PHI_GRID

    finite = 0.0
    small_pp_tail = mp.mpf("0")
    start = time.time()

    for index, prime in enumerate(primes, 1):
        max_p = 0.0
        q = float(prime)
        for _m in range(1, M_MAX+1):
            max_p = max(max_p, certified_sup_phi(q, phi, mesh, p))
            q *= prime
            if q**(-(0.5+float(p.d))) < 1e-16:
                break
        finite += max_p
        small_pp_tail += finite_prime_power_tail(prime, p)
        if index % PRINT_EVERY == 0 or index == len(primes):
            print(
                f"  {index:5d}/{len(primes)} primes; p={prime:7d}; "
                f"finite <= {finite:.12f}; elapsed={time.time()-start:.1f}s",
                flush=True,
            )

    large_prime_tail = prime_tail_m1(P_MAX, p)
    large_pp_tail = prime_tail_m_ge_2(P_MAX, p)
    total = mp.mpf(str(finite))+small_pp_tail+large_prime_tail+large_pp_tail

    print("Euler components")
    print("  finite part                 <=", mp.nstr(finite, 20))
    print("  small-prime power tail      <=", mp.nstr(small_pp_tail, 20))
    print("  large-prime m=1 tail        <=", mp.nstr(large_prime_tail, 20))
    print("  large-prime m>=2 tail       <=", mp.nstr(large_pp_tail, 20))
    print("  C_E total                   <=", mp.nstr(total, 25))
    return total, (finite, small_pp_tail, large_prime_tail, large_pp_tail)


# ===========================================================================
# PART C. GAMMA CERTIFICATE TARGET CHECK
# ===========================================================================
def bernoulli(n: int):
    return mp.bernoulli(n)


def loggamma_stirling(z):
    Z = z+GAMMA_SHIFT
    value = (Z-mp.mpf("0.5"))*mp.log(Z)-Z+mp.mpf("0.5")*mp.log(2*mp.pi)
    for k in range(1, GAMMA_NTERMS):
        B = bernoulli(2*k)
        value += B/(mp.mpf(2*k)*mp.mpf(2*k-1))*Z**(-(2*k-1))
    for j in range(GAMMA_SHIFT):
        value -= mp.log(z+j)
    return value


def psi_stirling(z):
    Z = z+GAMMA_SHIFT
    value = mp.log(Z)-mp.mpf("0.5")/Z
    for k in range(1, GAMMA_NTERMS):
        value -= bernoulli(2*k)/(mp.mpf(2*k))*Z**(-2*k)
    for j in range(GAMMA_SHIFT):
        value -= 1/(z+j)
    return value


def psi1_stirling(z):
    Z = z+GAMMA_SHIFT
    value = 1/Z+mp.mpf("0.5")/Z**2
    for k in range(1, GAMMA_NTERMS):
        value += bernoulli(2*k)*Z**(-(2*k+1))
    for j in range(GAMMA_SHIFT):
        value += 1/(z+j)**2
    return value


def psi2_stirling(z):
    Z = z+GAMMA_SHIFT
    value = -1/Z**2-1/Z**3
    for k in range(1, GAMMA_NTERMS):
        value -= (2*k+1)*bernoulli(2*k)*Z**(-(2*k+2))
    for j in range(GAMMA_SHIFT):
        value -= 2/(z+j)**3
    return value


def gamma_remainders(eps: int, T: mp.mpf, p=P) -> Tuple[mp.mpf, mp.mpf]:
    s1 = mp.mpc(mp.mpf("0.5")+p.d, T)
    s2 = mp.mpc(mp.mpf("0.5")+2*p.d, T)
    z1 = (s1+eps)/2
    z2 = (s2+eps)/2

    logF1 = -((s1+eps)/2)*mp.log(mp.pi)+loggamma_stirling(z1)
    logF2 = -((s2+eps)/2)*mp.log(mp.pi)+loggamma_stirling(z2)
    D = -mp.log(mp.pi)/2+psi_stirling(z1)/2
    Dp = psi1_stirling(z1)/4
    Dpp = psi2_stirling(z1)/8

    E1 = (2*mp.im(logF1)-mp.im(logF2))/mp.pi
    E2 = p.d*p.a1/4*mp.re(D)-p.d**2*p.a2/4*mp.re(Dp)
    E3 = p.a3/4*mp.im(Dp)
    E4 = -p.d**3*p.a4/8*mp.im(Dpp)

    Eu = 2*(E1+E2+E3+E4)
    El = 2*(E1-E2+E3+E4)
    main = T/mp.pi*mp.log(T/(2*mp.pi*mp.e))
    logterm = p.d*p.a1/4*mp.log(T/(2*mp.pi))
    return Eu-main-logterm, El-main+logterm


def certify_gamma_targets(p=P):
    print("\n[C] Gamma remainder target verification")
    print("---------------------------------------")
    max_gu = -mp.inf
    min_gl = mp.inf
    arg_gu = None
    arg_gl = None

    for i in range(GAMMA_SCAN_POINTS+1):
        u = mp.mpf(i)/GAMMA_SCAN_POINTS
        T = mp.e**(u*mp.log(GAMMA_SCAN_TMAX))
        for eps in (0, 1):
            gu, gl = gamma_remainders(eps, T, p)
            if gu > max_gu:
                max_gu, arg_gu = gu, (eps, T)
            if gl < min_gl:
                min_gl, arg_gl = gl, (eps, T)

    print("observed max G_u =", mp.nstr(max_gu, 25), "at", arg_gu)
    print("observed min G_l =", mp.nstr(min_gl, 25), "at", arg_gl)
    print("certified target G_u <=", p.gamma_u_cert)
    print("certified target G_l >=", p.gamma_l_cert)

    if max_gu > p.gamma_u_cert:
        raise RuntimeError("Gamma upper target is too small")
    if min_gl < p.gamma_l_cert:
        raise RuntimeError("Gamma lower target is too large")

    # The shifted-Stirling tail tends to +/-1/4. The chosen lower target
    # -0.251 and the candidate-specific upper target include the safety
    # margin used in the companion gamma lemma.
    print("GAMMA TARGET CHECK PASSED")
    return p.gamma_u_cert, p.gamma_l_cert, max_gu, min_gl


# ===========================================================================
# PART D. POLAR C3 CERTIFICATE
# ===========================================================================
def polar_iv_T(lo, hi, p=P):
    T = mp.iv.mpf([lo, hi])
    d = iv_const(p.d)
    a1 = iv_const(p.a1)
    a2 = iv_const(p.a2)
    a3 = iv_const(p.a3)
    a4 = iv_const(p.a4)
    xp = d+iv_const(mp.mpf("0.5"))
    xm = d-iv_const(mp.mpf("0.5"))
    yp = 2*d+iv_const(mp.mpf("0.5"))
    ym = 2*d-iv_const(mp.mpf("0.5"))

    E1 = (2/mp.iv.pi)*(
        2*mp.iv.atan2(T/xp, mp.iv.mpf([1, 1]))
        + 2*mp.iv.atan2(T/xm, mp.iv.mpf([1, 1]))
        - mp.iv.atan2(T/yp, mp.iv.mpf([1, 1]))
        - mp.iv.atan2(T/ym, mp.iv.mpf([1, 1]))
    )
    E2 = (d*a1/2)*(xp/(xp*xp+T*T)+xm/(xm*xm+T*T))
    E2 += (d*d*a2/2)*(
        (xp*xp-T*T)/(xp*xp+T*T)**2
        + (xm*xm-T*T)/(xm*xm+T*T)**2
    )
    E3 = (a3/2)*(
        2*xp*T/(xp*xp+T*T)**2
        + 2*xm*T/(xm*xm+T*T)**2
    )
    E4 = (d**3*a4/2)*(
        (3*xp*xp*T-T**3)/(xp*xp+T*T)**3
        + (3*xm*xm*T-T**3)/(xm*xm+T*T)**3
    )
    return E1+E2+E3+E4, -(E1-E2+E3+E4)


def polar_iv_u(lo, hi, p=P):
    # u=1/T, including u=0 for the infinite tail.
    u = mp.iv.mpf([lo, hi])
    d = iv_const(p.d)
    a1 = iv_const(p.a1)
    a2 = iv_const(p.a2)
    a3 = iv_const(p.a3)
    a4 = iv_const(p.a4)
    xp = d+iv_const(mp.mpf("0.5"))
    xm = d-iv_const(mp.mpf("0.5"))
    yp = 2*d+iv_const(mp.mpf("0.5"))
    ym = 2*d-iv_const(mp.mpf("0.5"))

    E1 = 2+(2/mp.iv.pi)*(
        -2*mp.iv.atan2(xp*u, mp.iv.mpf([1, 1]))
        -2*mp.iv.atan2(xm*u, mp.iv.mpf([1, 1]))
        +mp.iv.atan2(yp*u, mp.iv.mpf([1, 1]))
        +mp.iv.atan2(ym*u, mp.iv.mpf([1, 1]))
    )

    def r1(x):
        return x*u*u/(1+x*x*u*u)

    def r2(x):
        return u*u*(x*x*u*u-1)/(1+x*x*u*u)**2

    def i2(x):
        return 2*x*u**3/(1+x*x*u*u)**2

    def i3(x):
        return u**3*(3*x*x*u*u-1)/(1+x*x*u*u)**3

    E2 = (d*a1/2)*(r1(xp)+r1(xm))+(d*d*a2/2)*(r2(xp)+r2(xm))
    E3 = (a3/2)*(i2(xp)+i2(xm))
    E4 = (d**3*a4/2)*(i3(xp)+i3(xm))
    return E1+E2+E3+E4, -(E1-E2+E3+E4)


def prove_polar_interval(fun, lo, hi, target, depth=0):
    upper_part, lower_part = fun(lo, hi)
    worst = max(iv_upper(upper_part), iv_upper(lower_part))
    if worst <= target:
        return True, 1, worst, depth
    if depth >= POLAR_MAX_DEPTH:
        return False, 1, worst, depth
    mid = (mp.mpf(lo)+mp.mpf(hi))/2
    ok1, n1, w1, dep1 = prove_polar_interval(fun, lo, mid, target, depth+1)
    if not ok1:
        return False, n1, w1, dep1
    ok2, n2, w2, dep2 = prove_polar_interval(fun, mid, hi, target, depth+1)
    return ok2, n1+n2, max(w1, w2), max(dep1, dep2)


def certify_polar(p=P):
    print("\n[D] Polar-factor certificate")
    print("----------------------------")
    target = p.polar_target

    # Finite range [1,50], split geometrically to reduce interval dependency.
    bounds = [mp.mpf("1")]
    for k in range(1, 101):
        bounds.append(mp.e**(mp.log(POLAR_FINITE_TMAX)*k/100))

    nodes = 0
    worst = -mp.inf
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        ok, n, w, _dep = prove_polar_interval(lambda a, b: polar_iv_T(a, b, p), lo, hi, target)
        nodes += n
        worst = max(worst, w)
        if not ok:
            raise RuntimeError(f"Polar finite interval failed on [{lo},{hi}]")

    # Infinite tail: u=1/T in [0,1/50].
    tail_nodes = 0
    tail_worst = -mp.inf
    for k in range(100):
        lo = mp.mpf(k)/5000
        hi = mp.mpf(k+1)/5000
        ok, n, w, _dep = prove_polar_interval(lambda a, b: polar_iv_u(a, b, p), lo, hi, target)
        tail_nodes += n
        tail_worst = max(tail_worst, w)
        if not ok:
            raise RuntimeError(f"Polar tail interval failed on u in [{lo},{hi}]")

    print(f"finite range passed; nodes={nodes}; worst interval upper={mp.nstr(worst,25)}")
    print(f"infinite tail passed; nodes={tail_nodes}; worst interval upper={mp.nstr(tail_worst,25)}")
    print(f"CERTIFIED C3 < {target}")
    return target, max(worst, tail_worst)


# ===========================================================================
# PART E. FINAL AGGREGATION
# ===========================================================================
def round_up(x: mp.mpf, places: int) -> mp.mpf:
    factor = mp.mpf(10)**places
    return mp.ceil(x*factor)/factor


def write_csv(rows, path="fixed_C1_candidate_certificate.csv"):
    path_obj = Path(path)
    with path_obj.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "certified_value", "comment"])
        writer.writerows(rows)
    print("CSV written to:", path_obj.resolve())


def main():
    print("="*78)
    print("Full candidate-specific certification")
    print("="*78)
    print("active candidate:", ACTIVE_CANDIDATE)
    print(
        f"d={P.d}, a1={P.a1}, a2={P.a2}, a3={P.a3}, a4={P.a4}"
    )

    C1 = certify_kernel(P)
    CE, euler_parts = certify_euler(P)
    Gu, Gl, observed_Gu, observed_Gl = certify_gamma_targets(P)
    C3_target, C3_worst = certify_polar(P)

    C2_upper = CE+Gu
    C2_lower = CE-Gl
    C2 = max(C2_upper, C2_lower)

    C1_theorem = round_up(C1, 3)  # same displayed leading coefficient 0.194
    C2_theorem = round_up(C2, 3)
    C3_theorem = C3_target

    print("\nFINAL CERTIFIED CONSTANTS")
    print("=========================")
    print("C1 exact              =", mp.nstr(C1, 25))
    print("C_E                   <=", mp.nstr(CE, 25))
    print("G_u                   <=", Gu)
    print("G_l signed            >=", Gl)
    print("C_E + G_u             <=", mp.nstr(C2_upper, 25))
    print("C_E - G_l             <=", mp.nstr(C2_lower, 25))
    print("C2                    <=", mp.nstr(C2, 25))
    print("C3 trivial            < ", C3_target)
    print()
    print("Theorem-ready non-trivial Artin tuple:")
    print(f"  (C1,C2,C3)=({C1_theorem},{C2_theorem},0)")
    print("Theorem-ready trivial/Dedekind tuple:")
    print(f"  (C1,C2,C3)=({C1_theorem},{C2_theorem},{C3_theorem})")

    rows = [
        ("candidate", ACTIVE_CANDIDATE, "selected preset"),
        ("d", P.d, "input"),
        ("a1", P.a1, "input"),
        ("a2", P.a2, "input"),
        ("a3", P.a3, "input"),
        ("a4", P.a4, "input"),
        ("C1_exact", C1, "d*a1/4"),
        ("Euler_finite", euler_parts[0], "upper bound"),
        ("Euler_small_prime_power_tail", euler_parts[1], "upper bound"),
        ("Euler_large_prime_tail", euler_parts[2], "upper bound"),
        ("Euler_large_prime_power_tail", euler_parts[3], "upper bound"),
        ("C_E", CE, "upper bound"),
        ("G_u", Gu, "certified upper target"),
        ("G_l_signed", Gl, "certified signed lower target"),
        ("gamma_observed_max_Gu", observed_Gu, "diagnostic"),
        ("gamma_observed_min_Gl", observed_Gl, "diagnostic"),
        ("C2_upper_side", C2_upper, "C_E+G_u"),
        ("C2_lower_side", C2_lower, "C_E-G_l"),
        ("C2", C2, "maximum of two sides"),
        ("C3_target", C3_target, "strict certified upper bound"),
        ("C3_worst_interval_upper", C3_worst, "interval diagnostic"),
        ("C1_theorem", C1_theorem, "rounded upward"),
        ("C2_theorem", C2_theorem, "rounded upward"),
        ("C3_theorem", C3_theorem, "strict upper target"),
    ]
    write_csv(rows)


if __name__ == "__main__":
    main()
