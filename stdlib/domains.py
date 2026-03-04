# mlang/stdlib/domains.py
# MLang Standard Library — every domain, every operation
# This is the engine that makes MLang know "everything"

import math
import random
import statistics
import datetime
import re
import itertools
import functools


class DomainLibrary:
    def __init__(self):
        self._ops = {}
        self._build_all()

    def lookup(self, name: str):
        key = name.lower().strip().replace(" ", "_").replace("-", "_")
        return self._ops.get(key, None)

    def all_names(self):
        return sorted(self._ops.keys())

    def categories(self):
        return sorted({v["category"] for v in self._ops.values()})

    def ops_in_category(self, cat: str):
        return {k: v for k, v in self._ops.items() if v["category"] == cat}

    def _reg(self, names, fn, desc, category, args="variadic"):
        entry = {"fn": fn, "desc": desc, "category": category, "args": args}
        for name in names:
            key = name.lower().replace(" ", "_").replace("-", "_")
            self._ops[key] = entry

    def _build_all(self):
        # ── MATH BASIC ────────────────────────────────────────────
        self._reg(["add","plus","sum_of"],      lambda *a: sum(a),                                                  "sum",        "math")
        self._reg(["subtract","minus"],          lambda a,b: a-b,                                                     "a-b",        "math", 2)
        self._reg(["multiply","times","product"],lambda *a: functools.reduce(lambda x,y:x*y, a),                      "product",    "math")
        self._reg(["divide","divided_by"],       lambda a,b: a/b,                                                     "a/b",        "math", 2)
        self._reg(["modulo","mod","remainder"],  lambda a,b: a%b,                                                     "a%b",        "math", 2)
        self._reg(["raise","exponent","pow","raised_to","to_the_power_of","power_of"], lambda a,b: a**b,             "a^b",        "math", 2)
        self._reg(["square","squared"],          lambda a: a**2,                                                      "a²",         "math", 1)
        self._reg(["cube","cubed"],              lambda a: a**3,                                                      "a³",         "math", 1)
        self._reg(["square_root","sqrt","root"], lambda a: math.sqrt(a),                                              "√a",         "math", 1)
        self._reg(["cube_root"],                 lambda a: a**(1/3),                                                  "∛a",         "math", 1)
        self._reg(["nth_root"],                  lambda a,n: a**(1/n),                                                "ⁿ√a",        "math", 2)
        self._reg(["absolute","abs","absolute_value"], lambda a: abs(a),                                              "|a|",        "math", 1)
        self._reg(["negate","negative_of"],      lambda a: -a,                                                        "-a",         "math", 1)
        self._reg(["reciprocal","inverse"],      lambda a: 1/a,                                                       "1/a",        "math", 1)
        self._reg(["floor","round_down"],        lambda a: math.floor(a),                                             "⌊a⌋",        "math", 1)
        self._reg(["ceiling","ceil","round_up"], lambda a: math.ceil(a),                                              "⌈a⌉",        "math", 1)
        self._reg(["round","rounded"],           lambda a,n=0: round(a, int(n)),                                      "round",      "math")
        self._reg(["truncate","trunc"],          lambda a: math.trunc(a),                                             "trunc",      "math", 1)
        self._reg(["sign","signum"],             lambda a: (1 if a>0 else -1 if a<0 else 0),                          "sgn",        "math", 1)
        self._reg(["max","maximum","largest","biggest"], lambda *a: max(a),                                           "max",        "math")
        self._reg(["min","minimum","smallest"],  lambda *a: min(a),                                                   "min",        "math")
        self._reg(["average","mean","avg"],      lambda *a: sum(a)/len(a),                                            "mean",       "math")
        self._reg(["clamp","clip"],              lambda a,lo,hi: max(lo, min(hi,a)),                                  "clamp",      "math", 3)
        self._reg(["lerp","interpolate"],        lambda a,b,t: a+(b-a)*t,                                             "lerp",       "math", 3)

        # ── LOGARITHMS & EXPONENTIALS ────────────────────────────
        self._reg(["log","log10","log_base_10"], lambda a: math.log10(a),                                             "log₁₀",      "math", 1)
        self._reg(["ln","natural_log","log_base_e"], lambda a: math.log(a),                                          "ln",         "math", 1)
        self._reg(["log2","log_base_2"],         lambda a: math.log2(a),                                              "log₂",       "math", 1)
        self._reg(["log_base"],                  lambda a,b: math.log(a,b),                                          "log_b(a)",   "math", 2)
        self._reg(["exp","e_to_the_power"],      lambda a: math.exp(a),                                              "eᵃ",         "math", 1)

        # ── TRIGONOMETRY (degrees by default) ───────────────────
        self._reg(["sin","sine"],                lambda a: math.sin(math.radians(a)),                                 "sin(°)",     "trig", 1)
        self._reg(["cos","cosine"],              lambda a: math.cos(math.radians(a)),                                 "cos(°)",     "trig", 1)
        self._reg(["tan","tangent"],             lambda a: math.tan(math.radians(a)),                                 "tan(°)",     "trig", 1)
        self._reg(["asin","arcsin","inverse_sine"],   lambda a: math.degrees(math.asin(a)),                          "asin→°",     "trig", 1)
        self._reg(["acos","arccos","inverse_cosine"], lambda a: math.degrees(math.acos(a)),                          "acos→°",     "trig", 1)
        self._reg(["atan","arctan","inverse_tangent"],lambda a: math.degrees(math.atan(a)),                          "atan→°",     "trig", 1)
        self._reg(["atan2"],                     lambda y,x: math.degrees(math.atan2(y,x)),                          "atan2→°",    "trig", 2)
        self._reg(["hypotenuse","hypot"],        lambda a,b: math.hypot(a,b),                                        "hypot",      "trig", 2)
        self._reg(["degrees_to_radians","deg_to_rad","to_radians"], lambda a: math.radians(a),                       "°→rad",      "trig", 1)
        self._reg(["radians_to_degrees","rad_to_deg","to_degrees"], lambda a: math.degrees(a),                       "rad→°",      "trig", 1)
        self._reg(["sin_rad"],                   lambda a: math.sin(a),                                              "sin(rad)",   "trig", 1)
        self._reg(["cos_rad"],                   lambda a: math.cos(a),                                              "cos(rad)",   "trig", 1)
        self._reg(["tan_rad"],                   lambda a: math.tan(a),                                              "tan(rad)",   "trig", 1)
        self._reg(["sec","secant"],              lambda a: 1/math.cos(math.radians(a)),                              "sec(°)",     "trig", 1)
        self._reg(["csc","cosecant"],            lambda a: 1/math.sin(math.radians(a)),                              "csc(°)",     "trig", 1)
        self._reg(["cot","cotangent"],           lambda a: 1/math.tan(math.radians(a)),                              "cot(°)",     "trig", 1)
        self._reg(["sinh"],                      lambda a: math.sinh(a),                                              "sinh",       "trig", 1)
        self._reg(["cosh"],                      lambda a: math.cosh(a),                                              "cosh",       "trig", 1)
        self._reg(["tanh"],                      lambda a: math.tanh(a),                                              "tanh",       "trig", 1)

        # ── NUMBER THEORY ────────────────────────────────────────
        self._reg(["factorial"],                 lambda a: math.factorial(int(a)),                                    "n!",         "math", 1)
        self._reg(["fibonacci","fib"],           lambda n: self._fibonacci(int(n)),                                   "fib(n)",     "math", 1)
        self._reg(["is_prime","prime_check"],    lambda n: self._is_prime(int(n)),                                    "prime?",     "math", 1)
        self._reg(["gcd","greatest_common_divisor"], lambda a,b: math.gcd(int(a),int(b)),                            "gcd",        "math", 2)
        self._reg(["lcm","least_common_multiple"],lambda a,b: abs(int(a)*int(b))//math.gcd(int(a),int(b)),           "lcm",        "math", 2)
        self._reg(["is_even"],                   lambda a: int(a)%2==0,                                               "even?",      "math", 1)
        self._reg(["is_odd"],                    lambda a: int(a)%2!=0,                                               "odd?",       "math", 1)
        self._reg(["is_divisible_by","divisible"],lambda a,b: int(a)%int(b)==0,                                      "div?",       "math", 2)
        self._reg(["digit_count","digits_of"],   lambda a: len(str(abs(int(a)))),                                     "digits",     "math", 1)
        self._reg(["digit_sum"],                 lambda a: sum(int(d) for d in str(abs(int(a)))),                     "digitsum",   "math", 1)
        self._reg(["reverse_number"],            lambda a: int(str(int(a))[::-1]),                                    "rev num",    "math", 1)
        self._reg(["combinations","choose","ncr"],lambda n,r: math.comb(int(n),int(r)),                              "C(n,r)",     "math", 2)
        self._reg(["permutations","npr"],        lambda n,r: math.perm(int(n),int(r)),                               "P(n,r)",     "math", 2)
        self._reg(["to_binary","binary"],        lambda a: bin(int(a))[2:],                                           "→bin",       "math", 1)
        self._reg(["to_octal","octal"],          lambda a: oct(int(a))[2:],                                           "→oct",       "math", 1)
        self._reg(["to_hex","hex","hexadecimal"],lambda a: hex(int(a))[2:].upper(),                                  "→hex",       "math", 1)
        self._reg(["binary_to_decimal"],         lambda a: int(str(a),2),                                             "bin→dec",    "math", 1)
        self._reg(["hex_to_decimal"],            lambda a: int(str(a),16),                                            "hex→dec",    "math", 1)
        self._reg(["primes_up_to","list_primes"],lambda n: self._sieve(int(n)),                                       "primes≤n",   "math", 1)
        self._reg(["prime_factors","factorize"], lambda n: self._prime_factors(int(n)),                               "factors",    "math", 1)

        # ── STATISTICS ───────────────────────────────────────────
        self._reg(["median"],                    lambda *a: statistics.median(a),                                     "median",     "stats")
        self._reg(["mode"],                      lambda *a: statistics.mode(a),                                       "mode",       "stats")
        self._reg(["variance","var"],            lambda *a: statistics.variance(a),                                   "var",        "stats")
        self._reg(["std_dev","stdev","standard_deviation"], lambda *a: statistics.stdev(a),                          "σ",          "stats")
        self._reg(["pvariance","population_variance"], lambda *a: statistics.pvariance(a),                           "σ²pop",      "stats")
        self._reg(["pstdev","population_stdev"], lambda *a: statistics.pstdev(a),                                    "σpop",       "stats")
        self._reg(["geometric_mean"],            lambda *a: statistics.geometric_mean(a),                             "geo mean",   "stats")
        self._reg(["harmonic_mean"],             lambda *a: statistics.harmonic_mean(a),                              "harm mean",  "stats")
        self._reg(["data_range","range_of"],     lambda *a: max(a)-min(a),                                            "range",      "stats")
        self._reg(["sum"],                       lambda *a: sum(a),                                                   "Σ",          "stats")
        self._reg(["count","how_many"],          lambda *a: len(a),                                                   "count",      "stats")
        self._reg(["z_score","z_score"],         lambda x,mu,sigma: (x-mu)/sigma,                                    "z-score",    "stats", 3)
        self._reg(["percentile"],                lambda p,*a: self._percentile(list(a),p),                           "percentile", "stats")
        self._reg(["covariance"],                lambda *a: statistics.covariance(a[:len(a)//2], a[len(a)//2:]),     "cov",        "stats")
        self._reg(["correlation"],               lambda *a: statistics.correlation(a[:len(a)//2], a[len(a)//2:]),    "corr",       "stats")

        # ── PHYSICS ──────────────────────────────────────────────
        self._reg(["speed","velocity"],          lambda d,t: d/t,                                                     "d/t",        "physics", 2)
        self._reg(["distance","displacement"],   lambda v,t: v*t,                                                     "v×t",        "physics", 2)
        self._reg(["time_from_speed"],           lambda d,v: d/v,                                                     "d/v",        "physics", 2)
        self._reg(["acceleration"],              lambda v,t: v/t,                                                     "Δv/t",       "physics", 2)
        self._reg(["force"],                     lambda m,a: m*a,                                                     "F=ma",       "physics", 2)
        self._reg(["mass_from_force"],           lambda f,a: f/a,                                                     "m=F/a",      "physics", 2)
        self._reg(["momentum"],                  lambda m,v: m*v,                                                     "p=mv",       "physics", 2)
        self._reg(["kinetic_energy","ke"],       lambda m,v: 0.5*m*v**2,                                              "½mv²",       "physics", 2)
        self._reg(["potential_energy","pe"],     lambda m,h: m*9.80665*h,                                             "mgh",        "physics", 2)
        self._reg(["work","work_done"],          lambda f,d: f*d,                                                     "W=Fd",       "physics", 2)
        self._reg(["power"],                     lambda w,t: w/t,                                                     "P=W/t",      "physics", 2)
        self._reg(["pressure"],                  lambda f,a: f/a,                                                     "P=F/A",      "physics", 2)
        self._reg(["density"],                   lambda m,v: m/v,                                                     "ρ=m/V",      "physics", 2)
        self._reg(["wavelength"],                lambda v,f: v/f,                                                     "λ=v/f",      "physics", 2)
        self._reg(["frequency"],                 lambda v,wl: v/wl,                                                   "f=v/λ",      "physics", 2)
        self._reg(["voltage","ohms_voltage"],    lambda i,r: i*r,                                                     "V=IR",       "physics", 2)
        self._reg(["current","ohms_current"],    lambda v,r: v/r,                                                     "I=V/R",      "physics", 2)
        self._reg(["resistance"],                lambda v,i: v/i,                                                     "R=V/I",      "physics", 2)
        self._reg(["electric_power"],            lambda v,i: v*i,                                                     "P=VI",       "physics", 2)
        self._reg(["gravitational_force"],       lambda m1,m2,r: 6.674e-11*m1*m2/r**2,                               "F=Gm₁m₂/r²","physics", 3)
        self._reg(["free_fall_distance"],        lambda t: 0.5*9.80665*t**2,                                          "½gt²",       "physics", 1)
        self._reg(["free_fall_time"],            lambda h: math.sqrt(2*h/9.80665),                                    "√(2h/g)",    "physics", 1)
        self._reg(["centripetal_acceleration"],  lambda v,r: v**2/r,                                                  "v²/r",       "physics", 2)
        self._reg(["heat_energy","thermal_energy"], lambda m,c,dt: m*c*dt,                                            "Q=mcΔT",     "physics", 3)
        self._reg(["refractive_index"],          lambda c,v: c/v,                                                     "n=c/v",      "physics", 2)
        self._reg(["escape_velocity"],           lambda m,r: math.sqrt(2*6.674e-11*m/r),                              "v_esc",      "physics", 2)
        self._reg(["doppler_shift"],             lambda f,v_obs,v_wave: f*(v_wave+v_obs)/v_wave,                      "f'",         "physics", 3)
        self._reg(["de_broglie_wavelength"],     lambda m,v: 6.626e-34/(m*v),                                         "λ=h/mv",     "physics", 2)
        self._reg(["snells_law_angle"],          lambda n1,n2,theta1: math.degrees(math.asin(n1/n2*math.sin(math.radians(theta1)))), "Snell", "physics", 3)

        # ── CHEMISTRY ────────────────────────────────────────────
        self._reg(["moles"],                     lambda mass,M: mass/M,                                               "n=m/M",      "chemistry", 2)
        self._reg(["mass_from_moles"],           lambda n,M: n*M,                                                     "m=nM",       "chemistry", 2)
        self._reg(["molarity","concentration"],  lambda n,V: n/V,                                                     "c=n/V",      "chemistry", 2)
        self._reg(["ph"],                        lambda h: -math.log10(h),                                            "pH",         "chemistry", 1)
        self._reg(["poh"],                       lambda oh: -math.log10(oh),                                          "pOH",        "chemistry", 1)
        self._reg(["ideal_gas_pressure"],        lambda n,T,V: n*8.314*T/V,                                          "P=nRT/V",    "chemistry", 3)
        self._reg(["boyles_law_volume"],         lambda p1,v1,p2: p1*v1/p2,                                           "PV=k",       "chemistry", 3)
        self._reg(["charles_law_volume"],        lambda v1,t1,t2: v1*t2/t1,                                           "V/T=k",      "chemistry", 3)
        self._reg(["percent_composition"],       lambda part,whole: part/whole*100,                                   "% comp",     "chemistry", 2)
        self._reg(["half_life_remaining","radioactive_decay"], lambda a0,t,t_half: a0*(0.5**(t/t_half)),             "decay",      "chemistry", 3)
        self._reg(["dilution_volume"],           lambda c1,v1,c2: c1*v1/c2,                                           "C₁V₁/C₂",   "chemistry", 3)
        self._reg(["activation_energy"],         lambda k,A,T: -8.314*T*math.log(k/A),                               "Ea",         "chemistry", 3)

        # ── GEOMETRY 2D ──────────────────────────────────────────
        self._reg(["circle_area","area_of_circle"],           lambda r: math.pi*r**2,                                 "πr²",        "geometry", 1)
        self._reg(["circumference","circle_perimeter"],       lambda r: 2*math.pi*r,                                  "2πr",        "geometry", 1)
        self._reg(["rectangle_area","area_of_rectangle"],     lambda l,w: l*w,                                        "l×w",        "geometry", 2)
        self._reg(["rectangle_perimeter"],                    lambda l,w: 2*(l+w),                                    "2(l+w)",     "geometry", 2)
        self._reg(["square_area","area_of_square"],           lambda s: s**2,                                         "s²",         "geometry", 1)
        self._reg(["square_perimeter"],                       lambda s: 4*s,                                          "4s",         "geometry", 1)
        self._reg(["triangle_area","area_of_triangle"],       lambda b,h: 0.5*b*h,                                    "½bh",        "geometry", 2)
        self._reg(["herons_formula","triangle_area_from_sides"], lambda a,b,c: self._heron(a,b,c),                   "Heron",      "geometry", 3)
        self._reg(["triangle_perimeter"],                     lambda a,b,c: a+b+c,                                    "a+b+c",      "geometry", 3)
        self._reg(["trapezoid_area","area_of_trapezoid"],     lambda a,b,h: 0.5*(a+b)*h,                             "½(a+b)h",    "geometry", 3)
        self._reg(["ellipse_area","area_of_ellipse"],         lambda a,b: math.pi*a*b,                                "πab",        "geometry", 2)
        self._reg(["ellipse_perimeter"],                      lambda a,b: math.pi*(3*(a+b)-math.sqrt((3*a+b)*(a+3*b))), "ellipse P","geometry", 2)
        self._reg(["rhombus_area","area_of_rhombus"],         lambda d1,d2: 0.5*d1*d2,                                "½d₁d₂",     "geometry", 2)
        self._reg(["parallelogram_area"],                     lambda b,h: b*h,                                        "bh",         "geometry", 2)
        self._reg(["sector_area"],                            lambda r,deg: 0.5*r**2*math.radians(deg),               "½r²θ",       "geometry", 2)
        self._reg(["arc_length"],                             lambda r,deg: r*math.radians(deg),                      "rθ",         "geometry", 2)
        self._reg(["regular_polygon_area"],                   lambda n,s: (n*s**2)/(4*math.tan(math.pi/n)),           "reg poly",   "geometry", 2)
        self._reg(["rectangle_diagonal","diagonal_of_rectangle"], lambda l,w: math.sqrt(l**2+w**2),                  "√(l²+w²)",   "geometry", 2)
        self._reg(["square_diagonal"],                        lambda s: s*math.sqrt(2),                               "s√2",        "geometry", 1)

        # ── GEOMETRY 3D ──────────────────────────────────────────
        self._reg(["cube_volume","volume_of_cube"],           lambda s: s**3,                                         "s³",         "geometry", 1)
        self._reg(["cube_surface","surface_area_of_cube"],    lambda s: 6*s**2,                                       "6s²",        "geometry", 1)
        self._reg(["sphere_volume","volume_of_sphere"],       lambda r: (4/3)*math.pi*r**3,                           "4/3πr³",     "geometry", 1)
        self._reg(["sphere_surface","surface_area_of_sphere"],lambda r: 4*math.pi*r**2,                               "4πr²",       "geometry", 1)
        self._reg(["cylinder_volume","volume_of_cylinder"],   lambda r,h: math.pi*r**2*h,                             "πr²h",       "geometry", 2)
        self._reg(["cylinder_surface","surface_area_of_cylinder"], lambda r,h: 2*math.pi*r*(r+h),                    "2πr(r+h)",   "geometry", 2)
        self._reg(["cone_volume","volume_of_cone"],           lambda r,h: (1/3)*math.pi*r**2*h,                       "⅓πr²h",     "geometry", 2)
        self._reg(["cone_surface","surface_area_of_cone"],    lambda r,h: math.pi*r*(r+math.sqrt(r**2+h**2)),         "πr(r+l)",    "geometry", 2)
        self._reg(["pyramid_volume","volume_of_pyramid"],     lambda b,h: (1/3)*b*h,                                  "⅓Bh",       "geometry", 2)
        self._reg(["box_volume","cuboid_volume"],              lambda l,w,h: l*w*h,                                    "lwh",        "geometry", 3)
        self._reg(["box_surface","cuboid_surface"],            lambda l,w,h: 2*(l*w+w*h+h*l),                         "2(lw+wh+hl)","geometry", 3)
        self._reg(["torus_volume","volume_of_torus"],          lambda R,r: 2*math.pi**2*R*r**2,                       "2π²Rr²",     "geometry", 2)

        # ── FINANCE ──────────────────────────────────────────────
        self._reg(["simple_interest","si"],      lambda p,r,t: p*r/100*t,                                             "Prt/100",    "finance", 3)
        self._reg(["compound_interest","ci"],    lambda p,r,n,t: p*(1+r/(n*100))**(n*t)-p,                           "CI",         "finance", 4)
        self._reg(["future_value","compound_amount"], lambda p,r,n,t: p*(1+r/(n*100))**(n*t),                        "FV",         "finance", 4)
        self._reg(["present_value","pv"],        lambda fv,r,n,t: fv/(1+r/(n*100))**(n*t),                           "PV",         "finance", 4)
        self._reg(["roi","return_on_investment"],lambda gain,cost: (gain-cost)/cost*100,                              "ROI%",       "finance", 2)
        self._reg(["profit"],                    lambda rev,cost: rev-cost,                                           "profit",     "finance", 2)
        self._reg(["profit_margin","margin"],    lambda profit,rev: profit/rev*100,                                   "margin%",    "finance", 2)
        self._reg(["markup"],                    lambda cost,sell: (sell-cost)/cost*100,                              "markup%",    "finance", 2)
        self._reg(["break_even"],                lambda fixed,price,var: fixed/(price-var),                           "breakeven",  "finance", 3)
        self._reg(["emi","loan_payment","monthly_payment"], lambda p,r,n: p*(r/1200)*(1+r/1200)**n/((1+r/1200)**n-1),"EMI",        "finance", 3)
        self._reg(["discount_amount"],           lambda price,pct: price*pct/100,                                     "discount",   "finance", 2)
        self._reg(["after_discount","discounted_price"], lambda price,pct: price*(1-pct/100),                        "price-disc", "finance", 2)
        self._reg(["tax_amount"],                lambda price,rate: price*rate/100,                                   "tax",        "finance", 2)
        self._reg(["price_after_tax","with_tax"],lambda price,rate: price*(1+rate/100),                              "price+tax",  "finance", 2)
        self._reg(["cagr"],                      lambda s,e,y: ((e/s)**(1/y)-1)*100,                                 "CAGR%",      "finance", 3)
        self._reg(["rule_of_72"],                lambda r: 72/r,                                                      "72/r yrs",   "finance", 1)
        self._reg(["npv"],                       lambda rate,*cf: sum(c/(1+rate/100)**i for i,c in enumerate(cf)),   "NPV",        "finance")
        self._reg(["irr_approx"],                lambda *cf: self._irr(list(cf)),                                     "IRR%",       "finance")
        self._reg(["payback_period"],            lambda invest,annual: invest/annual,                                 "payback yrs","finance", 2)

        # ── UNIT CONVERSIONS — length ─────────────────────────────
        self._reg(["km_to_miles"],               lambda k: k*0.621371,  "km→mi",   "conversion", 1)
        self._reg(["miles_to_km"],               lambda m: m*1.60934,   "mi→km",   "conversion", 1)
        self._reg(["m_to_feet","meters_to_feet"],lambda m: m*3.28084,   "m→ft",    "conversion", 1)
        self._reg(["feet_to_meters"],            lambda f: f*0.3048,    "ft→m",    "conversion", 1)
        self._reg(["cm_to_inches"],              lambda c: c/2.54,      "cm→in",   "conversion", 1)
        self._reg(["inches_to_cm"],              lambda i: i*2.54,      "in→cm",   "conversion", 1)
        self._reg(["m_to_yards","meters_to_yards"], lambda m: m*1.09361,"m→yd",    "conversion", 1)
        self._reg(["yards_to_meters"],           lambda y: y*0.9144,    "yd→m",    "conversion", 1)
        self._reg(["mm_to_inches"],              lambda m: m/25.4,      "mm→in",   "conversion", 1)
        self._reg(["inches_to_mm"],              lambda i: i*25.4,      "in→mm",   "conversion", 1)
        self._reg(["light_years_to_km"],         lambda l: l*9.461e12,  "ly→km",   "conversion", 1)
        self._reg(["nautical_miles_to_km"],      lambda n: n*1.852,     "nm→km",   "conversion", 1)

        # ── UNIT CONVERSIONS — weight ─────────────────────────────
        self._reg(["kg_to_lbs","kg_to_pounds"],  lambda k: k*2.20462,   "kg→lbs",  "conversion", 1)
        self._reg(["lbs_to_kg","pounds_to_kg"],  lambda l: l/2.20462,   "lbs→kg",  "conversion", 1)
        self._reg(["grams_to_oz"],               lambda g: g*0.035274,  "g→oz",    "conversion", 1)
        self._reg(["oz_to_grams"],               lambda o: o*28.3495,   "oz→g",    "conversion", 1)
        self._reg(["tonnes_to_kg"],              lambda t: t*1000,      "t→kg",    "conversion", 1)
        self._reg(["stones_to_kg"],              lambda s: s*6.35029,   "st→kg",   "conversion", 1)

        # ── UNIT CONVERSIONS — temperature ────────────────────────
        self._reg(["celsius_to_fahrenheit","c_to_f","c_to_fahrenheit"], lambda c: c*9/5+32,       "°C→°F",  "conversion", 1)
        self._reg(["fahrenheit_to_celsius","f_to_c","f_to_celsius"],    lambda f: (f-32)*5/9,     "°F→°C",  "conversion", 1)
        self._reg(["celsius_to_kelvin","c_to_k"],                        lambda c: c+273.15,       "°C→K",   "conversion", 1)
        self._reg(["kelvin_to_celsius","k_to_c"],                        lambda k: k-273.15,       "K→°C",   "conversion", 1)
        self._reg(["fahrenheit_to_kelvin","f_to_k"],                     lambda f: (f-32)*5/9+273.15, "°F→K","conversion", 1)

        # ── UNIT CONVERSIONS — volume ─────────────────────────────
        self._reg(["liters_to_gallons","litres_to_gallons"], lambda l: l*0.264172, "L→gal",  "conversion", 1)
        self._reg(["gallons_to_liters"],                     lambda g: g*3.78541,  "gal→L",  "conversion", 1)
        self._reg(["ml_to_oz","ml_to_fluid_oz"],             lambda m: m*0.033814, "ml→floz","conversion", 1)
        self._reg(["oz_to_ml","fluid_oz_to_ml"],             lambda o: o*29.5735,  "floz→ml","conversion", 1)

        # ── UNIT CONVERSIONS — speed ──────────────────────────────
        self._reg(["kmh_to_mph","km/h_to_mph"], lambda k: k*0.621371,  "km/h→mph","conversion", 1)
        self._reg(["mph_to_kmh","mph_to_km/h"], lambda m: m*1.60934,   "mph→km/h","conversion", 1)
        self._reg(["m/s_to_km/h","mps_to_kmh"], lambda m: m*3.6,       "m/s→km/h","conversion", 1)
        self._reg(["km/h_to_m/s","kmh_to_mps"], lambda k: k/3.6,       "km/h→m/s","conversion", 1)
        self._reg(["knots_to_kmh"],              lambda n: n*1.852,     "kn→km/h", "conversion", 1)

        # ── UNIT CONVERSIONS — area ───────────────────────────────
        self._reg(["sq_m_to_sq_ft","m2_to_ft2"],     lambda m: m*10.7639,  "m²→ft²",  "conversion", 1)
        self._reg(["sq_ft_to_sq_m","ft2_to_m2"],     lambda f: f*0.092903, "ft²→m²",  "conversion", 1)
        self._reg(["acres_to_sq_m"],                 lambda a: a*4046.86,  "ac→m²",   "conversion", 1)
        self._reg(["hectares_to_acres"],              lambda h: h*2.47105,  "ha→ac",   "conversion", 1)
        self._reg(["sq_km_to_sq_miles"],              lambda k: k*0.386102, "km²→mi²", "conversion", 1)

        # ── UNIT CONVERSIONS — digital ────────────────────────────
        self._reg(["bytes_to_kb"],  lambda b: b/1024,      "B→KB",    "conversion", 1)
        self._reg(["kb_to_mb"],     lambda k: k/1024,      "KB→MB",   "conversion", 1)
        self._reg(["mb_to_gb"],     lambda m: m/1024,      "MB→GB",   "conversion", 1)
        self._reg(["gb_to_tb"],     lambda g: g/1024,      "GB→TB",   "conversion", 1)
        self._reg(["bytes_to_mb"],  lambda b: b/1024**2,   "B→MB",    "conversion", 1)
        self._reg(["bytes_to_gb"],  lambda b: b/1024**3,   "B→GB",    "conversion", 1)

        # ── UNIT CONVERSIONS — energy ─────────────────────────────
        self._reg(["joules_to_calories"], lambda j: j*0.239006, "J→cal",   "conversion", 1)
        self._reg(["calories_to_joules"], lambda c: c*4.184,    "cal→J",   "conversion", 1)
        self._reg(["kwh_to_joules"],      lambda k: k*3.6e6,    "kWh→J",   "conversion", 1)
        self._reg(["joules_to_kwh"],      lambda j: j/3.6e6,    "J→kWh",   "conversion", 1)
        self._reg(["watts_to_hp"],        lambda w: w/745.7,    "W→hp",    "conversion", 1)
        self._reg(["hp_to_watts"],        lambda h: h*745.7,    "hp→W",    "conversion", 1)

        # ── STRINGS ──────────────────────────────────────────────
        self._reg(["length","len","string_length"], lambda s: len(str(s)),                                            "len",        "strings", 1)
        self._reg(["uppercase","upper"],             lambda s: str(s).upper(),                                        "upper",      "strings", 1)
        self._reg(["lowercase","lower"],             lambda s: str(s).lower(),                                        "lower",      "strings", 1)
        self._reg(["title_case"],                    lambda s: str(s).title(),                                        "title",      "strings", 1)
        self._reg(["capitalize"],                    lambda s: str(s).capitalize(),                                   "cap",        "strings", 1)
        self._reg(["reverse_string","reverse"],      lambda s: str(s)[::-1],                                          "rev str",    "strings", 1)
        self._reg(["word_count","count_words"],      lambda s: len(str(s).split()),                                   "words",      "strings", 1)
        self._reg(["vowel_count","count_vowels"],    lambda s: sum(1 for c in str(s).lower() if c in 'aeiou'),        "vowels",     "strings", 1)
        self._reg(["consonant_count"],               lambda s: sum(1 for c in str(s).lower() if c.isalpha() and c not in 'aeiou'), "consonants","strings", 1)
        self._reg(["is_palindrome","palindrome_check"], lambda s: (lambda t: t==t[::-1])(str(s).lower().replace(" ","")), "palin?","strings", 1)
        self._reg(["contains","string_contains"],    lambda s,sub: str(sub) in str(s),                               "∋",          "strings", 2)
        self._reg(["starts_with"],                   lambda s,pre: str(s).startswith(str(pre)),                      "starts?",    "strings", 2)
        self._reg(["ends_with"],                     lambda s,suf: str(s).endswith(str(suf)),                        "ends?",      "strings", 2)
        self._reg(["replace_in","string_replace"],   lambda s,old,new: str(s).replace(str(old),str(new)),            "replace",    "strings", 3)
        self._reg(["strip","trim"],                  lambda s: str(s).strip(),                                        "strip",      "strings", 1)
        self._reg(["repeat_string"],                 lambda s,n: str(s)*int(n),                                       "repeat",     "strings", 2)
        self._reg(["is_anagram","anagram_check"],    lambda a,b: sorted(str(a).lower().replace(" ",""))==sorted(str(b).lower().replace(" ","")), "anagram?","strings", 2)
        self._reg(["char_at","character_at"],        lambda s,i: str(s)[int(i)],                                      "s[i]",       "strings", 2)
        self._reg(["index_of","find_in_string"],     lambda s,sub: str(s).find(str(sub)),                            "index",      "strings", 2)
        self._reg(["count_occurrences"],             lambda s,sub: str(s).count(str(sub)),                           "count occ",  "strings", 2)
        self._reg(["concatenate","concat"],          lambda *p: "".join(str(x) for x in p),                          "concat",     "strings")
        self._reg(["substring","slice_string"],      lambda s,a,b: str(s)[int(a):int(b)],                            "substr",     "strings", 3)
        self._reg(["ascii_value","ord"],             lambda c: ord(str(c)[0]),                                        "ord",        "strings", 1)
        self._reg(["char_from_ascii","chr"],         lambda n: chr(int(n)),                                           "chr",        "strings", 1)
        self._reg(["split_by"],                      lambda s,sep: str(s).split(str(sep)),                            "split",      "strings", 2)
        self._reg(["join_with"],                     lambda sep,*p: str(sep).join(str(x) for x in p),                "join",       "strings")
        self._reg(["pad_left","lpad"],               lambda s,n,c=" ": str(s).rjust(int(n),str(c)[0]),               "lpad",       "strings")
        self._reg(["pad_right","rpad"],              lambda s,n,c=" ": str(s).ljust(int(n),str(c)[0]),               "rpad",       "strings")
        self._reg(["count_lines"],                   lambda s: len(str(s).splitlines()),                              "lines",      "strings", 1)

        # ── RANDOM ───────────────────────────────────────────────
        self._reg(["random","random_number","random_int"], lambda a=1,b=100: random.randint(int(a),int(b)),           "rand",       "random")
        self._reg(["random_float"],                  lambda a=0,b=1: round(random.uniform(float(a),float(b)),4),      "randf",      "random")
        self._reg(["random_choice","pick_random"],   lambda *a: random.choice(a),                                     "choice",     "random")
        self._reg(["flip_coin","coin_flip"],         lambda: random.choice(["Heads","Tails"]),                        "coin",       "random", 0)
        self._reg(["roll_dice","dice_roll"],         lambda n=6: random.randint(1,int(n)),                            "dice",       "random")
        self._reg(["shuffle","random_shuffle"],      lambda *a: list(random.sample(a,len(a))),                        "shuffle",    "random")
        self._reg(["random_sample"],                 lambda k,*a: list(random.sample(a,int(k))),                      "sample",     "random")
        self._reg(["uuid","random_id"],              lambda: str(__import__('uuid').uuid4()),                          "uuid",       "random", 0)

        # ── DATE & TIME ───────────────────────────────────────────
        self._reg(["today","current_date"],          lambda: datetime.date.today().isoformat(),                       "today",      "datetime", 0)
        self._reg(["now","current_time"],            lambda: datetime.datetime.now().strftime("%H:%M:%S"),             "now",        "datetime", 0)
        self._reg(["current_year"],                  lambda: datetime.datetime.now().year,                            "year",       "datetime", 0)
        self._reg(["current_month"],                 lambda: datetime.datetime.now().month,                           "month",      "datetime", 0)
        self._reg(["current_day"],                   lambda: datetime.datetime.now().day,                             "day",        "datetime", 0)
        self._reg(["day_of_week","weekday"],         lambda: datetime.datetime.now().strftime("%A"),                  "weekday",    "datetime", 0)
        self._reg(["days_between","date_difference"],lambda d1,d2: abs((datetime.date.fromisoformat(str(d2))-datetime.date.fromisoformat(str(d1))).days), "days diff","datetime", 2)
        self._reg(["add_days","days_from_now"],      lambda n: (datetime.date.today()+datetime.timedelta(days=int(n))).isoformat(), "add days","datetime", 1)
        self._reg(["days_ago","subtract_days"],      lambda n: (datetime.date.today()-datetime.timedelta(days=int(n))).isoformat(), "days ago","datetime", 1)
        self._reg(["is_leap_year"],                  lambda y: (int(y)%4==0 and (int(y)%100!=0 or int(y)%400==0)),   "leap?",      "datetime", 1)
        self._reg(["unix_timestamp","epoch"],        lambda: int(datetime.datetime.now().timestamp()),                 "epoch",      "datetime", 0)
        self._reg(["seconds_to_hms","seconds_to_time"], lambda s: self._seconds_to_hms(int(s)),                      "s→hms",      "datetime", 1)
        self._reg(["hours_to_minutes"],              lambda h: h*60,    "h→min",  "datetime", 1)
        self._reg(["minutes_to_seconds"],            lambda m: m*60,    "min→s",  "datetime", 1)
        self._reg(["hours_to_seconds"],              lambda h: h*3600,  "h→s",    "datetime", 1)
        self._reg(["years_to_days"],                 lambda y: y*365.25,"y→days", "datetime", 1)

        # ── HEALTH & BIOLOGY ─────────────────────────────────────
        self._reg(["bmi","body_mass_index"],     lambda w,h: round(w/h**2,2),                                        "BMI",        "health", 2)
        self._reg(["bmi_category"],              lambda b: "Underweight" if b<18.5 else "Normal" if b<25 else "Overweight" if b<30 else "Obese", "BMI cat","health", 1)
        self._reg(["bmr_male"],                  lambda w,h,a: 88.362+13.397*w+4.799*h-5.677*a,                      "BMR male",   "health", 3)
        self._reg(["bmr_female"],                lambda w,h,a: 447.593+9.247*w+3.098*h-4.330*a,                      "BMR female", "health", 3)
        self._reg(["max_heart_rate"],            lambda age: 220-age,                                                 "HRmax",      "health", 1)
        self._reg(["target_heart_rate"],         lambda age,pct: (220-age)*pct/100,                                   "THR",        "health", 2)
        self._reg(["water_intake","daily_water"],lambda w: round(w*0.033,2),                                          "water L",    "health", 1)
        self._reg(["calories_burned"],           lambda met,w,h: met*w*h,                                             "cal burned", "health", 3)
        self._reg(["ideal_weight_male"],         lambda h: 50+2.3*((h/2.54)-60),                                      "ideal wt M", "health", 1)
        self._reg(["ideal_weight_female"],       lambda h: 45.5+2.3*((h/2.54)-60),                                    "ideal wt F", "health", 1)
        self._reg(["blood_alcohol","bac"],       lambda drinks,w,h: max(0, 0.806*drinks*1.2/(0.58*w)-0.017*h),       "BAC",        "health", 3)

        # ── ASTRONOMY ────────────────────────────────────────────
        self._reg(["light_travel_time"],         lambda d: d/299792.458,                                              "light time s","astronomy", 1)
        self._reg(["orbital_period"],            lambda a: a**1.5,                                                    "T years",    "astronomy", 1)
        self._reg(["angular_size"],              lambda s,d: math.degrees(math.atan(s/d)),                            "ang size°",  "astronomy", 2)
        self._reg(["parallax_distance"],         lambda p: 1/p,                                                       "parsecs",    "astronomy", 1)
        self._reg(["luminosity_ratio"],          lambda m1,m2: 2.512**(m2-m1),                                        "lum ratio",  "astronomy", 2)

        # ── CONSTANTS ────────────────────────────────────────────
        self._reg(["pi","π"],                    lambda: math.pi,                                                     "π",          "constants", 0)
        self._reg(["e","eulers_number"],         lambda: math.e,                                                      "e",          "constants", 0)
        self._reg(["golden_ratio","phi","φ"],    lambda: (1+math.sqrt(5))/2,                                          "φ",          "constants", 0)
        self._reg(["speed_of_light"],            lambda: 299792458,                                                   "c m/s",      "constants", 0)
        self._reg(["gravitational_constant","G"],lambda: 6.674e-11,                                                   "G",          "constants", 0)
        self._reg(["planck_constant"],           lambda: 6.626e-34,                                                   "h",          "constants", 0)
        self._reg(["avogadro_number","Na"],      lambda: 6.022e23,                                                    "Nₐ",         "constants", 0)
        self._reg(["boltzmann_constant","kB"],   lambda: 1.381e-23,                                                   "kB",         "constants", 0)
        self._reg(["gas_constant","R"],          lambda: 8.314,                                                       "R",          "constants", 0)
        self._reg(["electron_charge"],           lambda: 1.602e-19,                                                   "e C",        "constants", 0)
        self._reg(["gravity","g"],               lambda: 9.80665,                                                     "g m/s²",     "constants", 0)
        self._reg(["absolute_zero"],             lambda: -273.15,                                                     "-273.15°C",  "constants", 0)
        self._reg(["tau","τ"],                   lambda: 2*math.pi,                                                   "τ=2π",       "constants", 0)
        self._reg(["sqrt2","root_2"],            lambda: math.sqrt(2),                                                "√2",         "constants", 0)
        self._reg(["sqrt3","root_3"],            lambda: math.sqrt(3),                                                "√3",         "constants", 0)

        # ── ALGORITHMS ───────────────────────────────────────────
        self._reg(["sort_ascending","sort"],     lambda *a: sorted(a),                                                "sort↑",      "algorithms")
        self._reg(["sort_descending"],           lambda *a: sorted(a,reverse=True),                                  "sort↓",      "algorithms")
        self._reg(["unique","deduplicate"],      lambda *a: list(dict.fromkeys(a)),                                   "unique",     "algorithms")
        self._reg(["is_sorted"],                 lambda *a: list(a)==sorted(a),                                       "sorted?",    "algorithms")
        self._reg(["flatten"],                   lambda *a: list(itertools.chain.from_iterable([[x] if not isinstance(x,list) else x for x in a])), "flatten","algorithms")
        self._reg(["binary_search"],             lambda target,*arr: self._binary_search(target,list(arr)),           "bin search", "algorithms")
        self._reg(["linear_search"],             lambda target,*arr: self._linear_search(target,list(arr)),           "lin search", "algorithms")

        # ── LOGIC ────────────────────────────────────────────────
        self._reg(["logical_and"],               lambda a,b: bool(a) and bool(b),                                     "AND",        "logic", 2)
        self._reg(["logical_or"],                lambda a,b: bool(a) or bool(b),                                      "OR",         "logic", 2)
        self._reg(["logical_not"],               lambda a: not bool(a),                                               "NOT",        "logic", 1)
        self._reg(["xor"],                       lambda a,b: bool(a)^bool(b),                                         "XOR",        "logic", 2)
        self._reg(["all_of"],                    lambda *a: all(bool(x) for x in a),                                  "all?",       "logic")
        self._reg(["any_of"],                    lambda *a: any(bool(x) for x in a),                                  "any?",       "logic")
        self._reg(["ternary","if_then_else"],     lambda cond,a,b: a if cond else b,                                  "cond?a:b",   "logic", 3)

        # ── GENERAL COMPUTING ────────────────────────────────────
        self._reg(["evaluate","compute","calculate","eval"], lambda expr: self._safe_eval(str(expr)),                 "eval",       "computing", 1)
        self._reg(["to_int","cast_to_int"],      lambda a: int(float(str(a))),                                        "int()",      "computing", 1)
        self._reg(["to_float","cast_to_float"],  lambda a: float(str(a)),                                             "float()",    "computing", 1)
        self._reg(["to_string","str_of"],        lambda a: str(a),                                                    "str()",      "computing", 1)
        self._reg(["to_bool"],                   lambda a: bool(a),                                                   "bool()",     "computing", 1)
        self._reg(["type_of","typeof"],          lambda a: type(a).__name__,                                          "type",       "computing", 1)
        self._reg(["is_empty","is_null"],        lambda a: a is None or str(a).strip()=="",                           "empty?",     "computing", 1)
        self._reg(["bit_and"],                   lambda a,b: int(a)&int(b),                                           "AND bits",   "computing", 2)
        self._reg(["bit_or"],                    lambda a,b: int(a)|int(b),                                           "OR bits",    "computing", 2)
        self._reg(["bit_xor"],                   lambda a,b: int(a)^int(b),                                           "XOR bits",   "computing", 2)
        self._reg(["bit_not"],                   lambda a: ~int(a),                                                   "~bits",      "computing", 1)
        self._reg(["shift_left","shl"],          lambda a,n: int(a)<<int(n),                                          "<<",         "computing", 2)
        self._reg(["shift_right","shr"],         lambda a,n: int(a)>>int(n),                                          ">>",         "computing", 2)

    # ── HELPER IMPLEMENTATIONS ───────────────────────────────────

    def _fibonacci(self, n):
        if n < 0: return None
        a, b = 0, 1
        for _ in range(n): a, b = b, a+b
        return a

    def _is_prime(self, n):
        if n < 2: return False
        if n == 2: return True
        if n % 2 == 0: return False
        for i in range(3, int(math.sqrt(n))+1, 2):
            if n % i == 0: return False
        return True

    def _heron(self, a, b, c):
        s = (a+b+c)/2
        return math.sqrt(max(0, s*(s-a)*(s-b)*(s-c)))

    def _percentile(self, data, p):
        sd = sorted(data)
        idx = (len(sd)-1)*p/100
        lo, hi = int(idx), min(int(idx)+1, len(sd)-1)
        return sd[lo]*(1-(idx-lo)) + sd[hi]*(idx-lo)

    def _binary_search(self, target, arr):
        s = sorted(arr)
        lo, hi = 0, len(s)-1
        while lo <= hi:
            mid = (lo+hi)//2
            if s[mid] == target: return mid
            elif s[mid] < target: lo = mid+1
            else: hi = mid-1
        return -1

    def _linear_search(self, target, arr):
        for i, x in enumerate(arr):
            if x == target: return i
        return -1

    def _sieve(self, n):
        if n < 2: return []
        sieve = [True]*(n+1); sieve[0]=sieve[1]=False
        for i in range(2, int(math.sqrt(n))+1):
            if sieve[i]:
                for j in range(i*i, n+1, i): sieve[j] = False
        return [i for i in range(n+1) if sieve[i]]

    def _prime_factors(self, n):
        factors, d = [], 2
        while d*d <= n:
            while n%d==0: factors.append(d); n//=d
            d += 1
        if n > 1: factors.append(n)
        return factors

    def _seconds_to_hms(self, s):
        return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"

    def _irr(self, cashflows):
        """Approximate IRR using Newton's method."""
        rate = 0.1
        for _ in range(1000):
            npv  = sum(cf/(1+rate)**i for i, cf in enumerate(cashflows))
            dnpv = sum(-i*cf/(1+rate)**(i+1) for i, cf in enumerate(cashflows))
            if dnpv == 0: break
            rate -= npv/dnpv
            if abs(npv) < 1e-6: break
        return round(rate*100, 4)

    def _safe_eval(self, expr):
        allowed = {
            'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
            'sqrt': math.sqrt, 'log': math.log10, 'ln': math.log,
            'exp': math.exp, 'abs': abs, 'round': round,
            'floor': math.floor, 'ceil': math.ceil,
            'pi': math.pi, 'e': math.e,
            'pow': pow, 'max': max, 'min': min, 'sum': sum,
        }
        try:
            cleaned = re.sub(r'[^0-9+\-*/().%\s,a-zA-Z_^]', '', expr).replace('^','**')
            return eval(cleaned, {"__builtins__": {}}, allowed)
        except Exception as ex:
            return f"[eval error: {ex}]"


# Singleton — import and use directly
STDLIB = DomainLibrary()
