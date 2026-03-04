#!/usr/bin/env python3
"""
MLang Test Suite
=================
Full regression tests for all 5 phases.
Uses only stdlib (unittest) — no pytest required.

Run:
  python3 tests/test_all.py
  python3 tests/test_all.py -v           # verbose
  python3 tests/test_all.py TestPhase1   # single class
"""

import sys
import os
import io
import json
import math
import contextlib
import unittest

# Make sure mlang root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def run_mlang(query: str) -> str:
    """Run a query through the full MLang executor. Returns output string."""
    from memory.memory import Memory
    from parser.parser import Parser
    from runtime.executor import Executor
    from runtime.explainer import Explainer
    from clarifier.clarifier import Clarifier
    mem = Memory()
    ex  = Executor(mem, Parser(mem), Clarifier(mem), Explainer(mem))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ex.run(query)
    return buf.getvalue().replace("[MLang] ", "").strip()


def run_math(query: str) -> str:
    from math_engine.parser import solve_math
    return solve_math(query) or ""


def run_knowledge(query: str) -> str:
    from knowledge.parser import solve_knowledge
    return solve_knowledge(query) or ""


def run_phase3(query: str) -> str:
    from language.phase3 import solve_phase3
    return solve_phase3(query) or ""


def run_live(query: str) -> str:
    from live_data.parser import solve_live
    return solve_live(query) or ""


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Mathematics
# ─────────────────────────────────────────────────────────────────────────────

class TestPhase1Arithmetic(unittest.TestCase):
    def test_basic_add(self):         self.assertIn("7",    run_math("3 + 4"))
    def test_basic_mul(self):         self.assertIn("12",   run_math("3 * 4"))
    def test_float(self):             self.assertIn("3.14", run_math("3.14"))
    def test_exponent(self):          self.assertIn("8",    run_math("2^3"))
    def test_large_number(self):      self.assertIn("1000000", run_math("1000 * 1000"))
    def test_negative(self):          self.assertIn("-5",   run_math("-5"))
    def test_modulo(self):            self.assertIn("1",    run_math("10 mod 3"))

class TestPhase1Algebra(unittest.TestCase):
    def test_linear_eq(self):
        r = run_math("solve 2x + 3 = 7")
        self.assertIn("2", r)

    def test_quadratic(self):
        r = run_math("solve x^2 - 5x + 6 = 0")
        self.assertIn("2", r)
        self.assertIn("3", r)

    def test_system_of_equations(self):
        r = run_math("solve 2x + y = 5 and x - y = 1")
        self.assertIn("2", r)

    def test_inequality(self):
        r = run_math("solve x^2 < 4")
        self.assertTrue(len(r) > 0)

class TestPhase1Calculus(unittest.TestCase):
    def test_integral_sin(self):
        r = run_math("integrate sin(x) from 0 to pi")
        self.assertIn("2", r)

    def test_integral_polynomial(self):
        r = run_math("integrate x^2 dx")
        self.assertIn("x", r.lower())

    def test_derivative(self):
        r = run_math("d/dx(x^3)")
        self.assertIn("3", r)

    def test_limit(self):
        r = run_math("limit of sin(x)/x as x→0")
        self.assertIn("1", r)

class TestPhase1LinearAlgebra(unittest.TestCase):
    def test_determinant(self):
        r = run_math("determinant of [[1,2],[3,4]]")
        self.assertIn("-2", r)

    def test_eigenvalues(self):
        r = run_math("eigenvalues of [[2,1],[1,2]]")
        self.assertIn("3", r)

    def test_matrix_inverse(self):
        r = run_math("inverse of [[2,0],[0,2]]")
        self.assertIn("0.5", r)

class TestPhase1Statistics(unittest.TestCase):
    def test_mean(self):
        r = run_math("mean of 2 4 6 8 10")
        self.assertIn("6", r)

    def test_std_dev(self):
        r = run_math("standard deviation of 2 4 6 8 10")
        self.assertTrue(len(r) > 0)

    def test_sum_series(self):
        r = run_math("sum of n^2 for n=1 to 10")
        self.assertIn("385", r)

class TestPhase1NumberTheory(unittest.TestCase):
    def test_prime_check(self):
        r = run_math("is 104729 prime")
        self.assertIn("prime", r.lower())

    def test_factorization(self):
        r = run_math("prime factorization of 360")
        self.assertIn("2", r)

    def test_gcd(self):
        r = run_math("gcd of 48 and 36")
        self.assertIn("12", r)

class TestPhase1Conversions(unittest.TestCase):
    def test_km_to_miles(self):
        r = run_math("100 km to miles")
        self.assertIn("62", r)

    def test_celsius_to_fahrenheit(self):
        r = run_math("100 celsius to fahrenheit")
        self.assertIn("212", r)

    def test_kg_to_lb(self):
        r = run_math("70 kg to lb")
        self.assertIn("154", r)

# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Knowledge
# ─────────────────────────────────────────────────────────────────────────────

class TestPhase2Physics(unittest.TestCase):
    def test_newtons_second_law(self):
        r = run_knowledge("F = ma with m=10 a=5")
        self.assertIn("50", r)

    def test_kinetic_energy(self):
        r = run_knowledge("kinetic energy m=2 v=10")
        self.assertIn("100", r)

    def test_carnot(self):
        r = run_knowledge("carnot efficiency Tc=300 Th=600")
        self.assertIn("0.5", r)

    def test_escape_velocity(self):
        r = run_knowledge("escape velocity of Earth")
        self.assertIn("km/s", r)

    def test_time_dilation(self):
        r = run_knowledge("time dilation v=0.8c")
        self.assertTrue(len(r) > 5)

    def test_constant_c(self):
        r = run_knowledge("speed of light")
        self.assertIn("299", r)

    def test_ISA_atmosphere(self):
        r = run_knowledge("ISA atmosphere at 10000 m")
        self.assertIn("Temperature", r)

class TestPhase2Chemistry(unittest.TestCase):
    def test_molar_mass_water(self):
        r = run_knowledge("molar mass of H2O")
        self.assertIn("18", r)

    def test_molar_mass_glucose(self):
        r = run_knowledge("molar mass of C6H12O6")
        self.assertIn("180", r)

    def test_balance_simple(self):
        r = run_knowledge("balance Fe + O2 -> Fe2O3")
        self.assertIn("Balanced", r)

    def test_balance_combustion(self):
        r = run_knowledge("balance C3H8 + O2 -> CO2 + H2O")
        self.assertIn("Balanced", r)

    def test_element_lookup(self):
        r = run_knowledge("element gold")
        self.assertIn("Au", r)

    def test_element_by_number(self):
        r = run_knowledge("element 79")
        self.assertIn("Gold", r)

    def test_pH_calculation(self):
        r = run_knowledge("pH of 0.001 M solution")
        self.assertIn("3", r)

    def test_half_life(self):
        r = run_knowledge("half life k=0.05")
        self.assertIn("13", r)

class TestPhase2Geography(unittest.TestCase):
    def test_city_distance(self):
        r = run_knowledge("distance from London to Paris")
        self.assertIn("343", r)

    def test_country_lookup(self):
        r = run_knowledge("country Germany")
        self.assertIn("Berlin", r)

    def test_planet_lookup(self):
        r = run_knowledge("planet Jupiter")
        self.assertIn("Jupiter", r)

class TestPhase2Aerospace(unittest.TestCase):
    def test_tsiolkovsky(self):
        r = run_knowledge("tsiolkovsky Isp=300 m0=10000 mf=3000")
        self.assertIn("km/s", r)

    def test_orbital_period(self):
        r = run_knowledge("orbital period r=6778000")
        self.assertTrue(len(r) > 5)

# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — Language Maturity
# ─────────────────────────────────────────────────────────────────────────────

class TestPhase3NLRobustness(unittest.TestCase):
    def test_escape_velocity_loose(self):
        r = run_phase3("how fast to escape earth gravity")
        self.assertTrue(len(r) > 5)

    def test_boiling_point(self):
        r = run_phase3("whats the boiling point of water")
        self.assertIn("100", r)

    def test_boiling_point_element(self):
        r = run_phase3("boiling point of gold")
        self.assertIn("3243", r)

class TestPhase3UnitAware(unittest.TestCase):
    def test_force_multiplication(self):
        r = run_phase3("9.8 m/s^2 * 70 kg")
        self.assertIn("686", r)

    def test_conversion_chain(self):
        r = run_phase3("60 mph to m/s then to km/h")
        self.assertIn("km/h", r)

class TestPhase3Comparison(unittest.TestCase):
    def test_speed_comparison(self):
        r = run_phase3("which is faster sound or light")
        self.assertIn("light", r.lower())

    def test_mass_comparison(self):
        r = run_phase3("compare mass of Earth and Jupiter")
        self.assertIn("Jupiter", r)

    def test_ranking(self):
        r = run_phase3("rank elements by atomic mass: Fe Cu Au Ag")
        self.assertIn("Gold", r)

class TestPhase3WordProblems(unittest.TestCase):
    def test_speed_problem(self):
        r = run_phase3("A car travels 120 km in 1.5 hours. What is its average speed?")
        self.assertIn("speed", r.lower())

    def test_free_fall(self):
        r = run_phase3("A 5 kg ball dropped from 20m. velocity at impact?")
        self.assertIn("velocity", r.lower())

class TestPhase3Features(unittest.TestCase):
    def test_explain_mode(self):
        r = run_phase3("explain carnot efficiency")
        self.assertIn("Carnot", r)

    def test_batch_mode(self):
        r = run_phase3("calculate: molar mass H2O, molar mass CO2, molar mass NaCl")
        self.assertIn("Batch", r)

    def test_shorthand_pendulum(self):
        r = run_phase3("T = 2pi*sqrt(L/g) L=1")
        self.assertIn("pendulum", r.lower())

    def test_shorthand_de_broglie(self):
        r = run_phase3("lambda = h/mv m=9.1e-31 v=1e6")
        self.assertIn("lam", r.lower())

    def test_conversion_chain(self):
        r = run_phase3("express 1 light year in km and AU")
        self.assertIn("au", r.lower())

    def test_helpful_error(self):
        r = run_phase3("integrate the spin")
        self.assertIn("integrate", r.lower())

    def test_variable_assignment(self):
        r = run_phase3("let mass = 70")
        self.assertIn("mass", r)

# ─────────────────────────────────────────────────────────────────────────────
# Phase 4 — Live Data
# ─────────────────────────────────────────────────────────────────────────────

class TestPhase4Exchange(unittest.TestCase):
    def test_usd_to_eur(self):
        r = run_live("USD to EUR")
        self.assertIn("EUR", r)

    def test_convert_amount(self):
        r = run_live("convert 1000 USD to JPY")
        self.assertIn("JPY", r)

    def test_euro_rate(self):
        r = run_live("what is the euro worth")
        self.assertIn("EUR", r)

    def test_bitcoin(self):
        r = run_live("price of bitcoin")
        self.assertIn("BTC", r)

class TestPhase4Stocks(unittest.TestCase):
    def test_aapl(self):
        r = run_live("price of AAPL")
        self.assertIn("AAPL", r)

    def test_company_name(self):
        r = run_live("Tesla stock price")
        self.assertIn("TSLA", r)

    def test_sp500(self):
        r = run_live("S&P 500")
        self.assertIn("GSPC", r)

    def test_dow_jones(self):
        r = run_live("Dow Jones")
        self.assertIn("DJI", r)

class TestPhase4Weather(unittest.TestCase):
    def test_london_weather(self):
        r = run_live("weather in London")
        self.assertIn("London", r)

    def test_forecast(self):
        r = run_live("weather forecast Paris")
        self.assertIn("Paris", r)

    def test_rain_probability(self):
        r = run_live("will it rain in Mumbai")
        self.assertIn("Mumbai", r)

class TestPhase4Demographics(unittest.TestCase):
    def test_population_india(self):
        r = run_live("population of India")
        self.assertIn("billion", r)

    def test_world_population(self):
        r = run_live("population of the world")
        self.assertIn("billion", r)

    def test_gdp_germany(self):
        r = run_live("GDP of Germany")
        self.assertIn("trillion", r)

    def test_gdp_per_capita(self):
        r = run_live("GDP per capita of Japan")
        self.assertIn("per capita", r.lower())

    def test_unemployment(self):
        r = run_live("unemployment rate USA")
        self.assertIn("United", r)

class TestPhase4Commodities(unittest.TestCase):
    def test_gold(self):
        r = run_live("price of gold")
        self.assertIn("Gold", r)

    def test_silver(self):
        r = run_live("silver price")
        self.assertIn("Silver", r)

    def test_oil(self):
        r = run_live("oil price")
        self.assertIn("WTI", r)

class TestPhase4News(unittest.TestCase):
    def test_latest_news(self):
        r = run_live("latest news")
        self.assertIn("headline", r.lower())

    def test_topic_news(self):
        r = run_live("news about AI")
        self.assertIn("ai", r.lower())

# ─────────────────────────────────────────────────────────────────────────────
# Phase 5 — Deployment
# ─────────────────────────────────────────────────────────────────────────────

class TestPhase5Config(unittest.TestCase):
    def test_config_loads(self):
        from config import cfg
        self.assertIsNotNone(cfg)

    def test_config_has_port(self):
        from config import cfg
        self.assertIsNotNone(cfg.server_port)

    def test_config_save(self):
        from config import cfg
        cfg.save({"_test_key": "test_value"})
        cfg.reload()
        self.assertEqual(cfg.get("_test_key"), "test_value")

class TestPhase5Sessions(unittest.TestCase):
    def setUp(self):
        from session_store import delete_session
        delete_session("unittest-session")

    def test_save_load(self):
        from session_store import save_session, load_session
        save_session("unittest-session", {"x": 42, "y": 3.14})
        loaded = load_session("unittest-session")
        self.assertEqual(loaded["x"], 42)
        self.assertAlmostEqual(loaded["y"], 3.14, places=2)

    def test_delete(self):
        from session_store import save_session, load_session, delete_session
        save_session("unittest-session", {"z": 99})
        delete_session("unittest-session")
        self.assertEqual(load_session("unittest-session"), {})

    def test_list(self):
        from session_store import save_session, list_sessions
        save_session("unittest-session", {"a": 1})
        sessions = list_sessions()
        names = [s["name"] for s in sessions]
        self.assertIn("unittest-session", names)

    def tearDown(self):
        from session_store import delete_session
        delete_session("unittest-session")

class TestPhase5Startup(unittest.TestCase):
    def test_health_check(self):
        from startup import health_check
        hc = health_check(use_color=False)
        self.assertIn("phases", hc)
        self.assertEqual(len(hc["phases"]), 4)

    def test_all_phases_ok(self):
        from startup import health_check
        hc = health_check(use_color=False)
        for num, info in hc["phases"].items():
            self.assertTrue(info["ok"], f"Phase {num} ({info['name']}) failed to load")

    def test_banner_output(self):
        from startup import print_banner
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            print_banner(port=8080, use_color=False)
        banner = buf.getvalue()
        self.assertIn("5.0.0", banner)
        self.assertIn("8080", banner)

class TestPhase5Logging(unittest.TestCase):
    def test_log_query(self):
        from mlang_log import log_query, get_recent_logs
        log_query("unittest query", phase=1, elapsed_ms=5.0)
        logs = get_recent_logs(10)
        self.assertTrue(any("unittest query" in l for l in logs))

    def test_log_path(self):
        from mlang_log import get_log_path
        path = get_log_path()
        self.assertTrue(path.endswith(".log"))

class TestPhase5API(unittest.TestCase):
    def setUp(self):
        import server_v2 as sv
        sv.app.config["TESTING"] = True
        self.client = sv.app.test_client()
        self.headers = {"X-Session-Id": "unittest"}

    def test_health(self):
        r = self.client.get("/api/health")
        d = json.loads(r.data)
        self.assertEqual(d["status"], "healthy")

    def test_version(self):
        r = self.client.get("/api/version")
        d = json.loads(r.data)
        self.assertIn("5.0.0", d["version"])

    def test_run_query(self):
        r = self.client.post("/api/run",
                              json={"code": "molar mass H2O"},
                              headers=self.headers)
        d = json.loads(r.data)
        self.assertTrue(d["ok"])
        self.assertIn("18", d.get("output", ""))

    def test_batch(self):
        r = self.client.post("/api/batch",
                              json={"queries": ["element gold", "molar mass H2O"]},
                              headers=self.headers)
        d = json.loads(r.data)
        self.assertEqual(len(d["results"]), 2)

    def test_reset(self):
        r = self.client.post("/api/reset", headers=self.headers)
        d = json.loads(r.data)
        self.assertTrue(d["ok"])

    def test_memory(self):
        r = self.client.get("/api/memory", headers=self.headers)
        d = json.loads(r.data)
        self.assertIn("memory", d)

    def test_web_ui(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"MLang", r.data)

class TestPhase5Cache(unittest.TestCase):
    def test_sqlite_cache(self):
        from live_data.client_v2 import _disk, Citation
        import time
        cit = Citation("test", "http://test.com", time.time())
        _disk.set("test_key", {"value": 42}, cit, 300)
        data, loaded_cit = _disk.get("test_key")
        self.assertEqual(data["value"], 42)

    def test_mode_detection(self):
        from live_data.client_v2 import MOCK_MODE
        # In test environment, network is off, so should be mock
        self.assertIsInstance(MOCK_MODE, bool)

# ─────────────────────────────────────────────────────────────────────────────
# Integration — end to end through executor
# ─────────────────────────────────────────────────────────────────────────────

class TestIntegration(unittest.TestCase):
    def test_math_end_to_end(self):
        self.assertIn("2", run_mlang("solve x^2 - 5x + 6 = 0"))

    def test_chemistry_end_to_end(self):
        self.assertIn("Balanced", run_mlang("balance Fe + O2 -> Fe2O3"))

    def test_live_data_end_to_end(self):
        r = run_mlang("price of gold")
        self.assertIn("Gold", r)

    def test_variable_persistence(self):
        from memory.memory import Memory
        from parser.parser import Parser
        from runtime.executor import Executor
        from runtime.explainer import Explainer
        from clarifier.clarifier import Clarifier
        mem = Memory()
        ex  = Executor(mem, Parser(mem), Clarifier(mem), Explainer(mem))
        def _run(q):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf): ex.run(q)
            return buf.getvalue().strip()
        _run("let mass = 70")
        _run("let v = 10")
        r = _run("kinetic energy m=mass v=v")
        self.assertIn("kinetic", r.lower())

    def test_phase3_language_end_to_end(self):
        r = run_mlang("explain carnot efficiency")
        self.assertIn("Carnot", r)

    def test_phase3_batch_end_to_end(self):
        r = run_mlang("calculate: molar mass H2O, molar mass CO2")
        self.assertIn("Batch", r)

    def test_phase4_live_end_to_end(self):
        r = run_mlang("weather in London")
        self.assertIn("London", r)


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def run_suite(verbosity: int = 1, pattern: str = None):
    loader = unittest.TestLoader()
    if pattern:
        suite = loader.loadTestsFromName(pattern, sys.modules[__name__])
    else:
        suite = loader.loadTestsFromModule(sys.modules[__name__])

    runner = unittest.TextTestRunner(verbosity=verbosity, stream=sys.stdout)
    result = runner.run(suite)

    # Summary
    total   = result.testsRun
    passed  = total - len(result.failures) - len(result.errors) - len(result.skipped)
    print(f"\n{'='*65}")
    print(f"MLang Test Suite — {passed}/{total} passing")
    if result.failures:
        print(f"  Failures: {len(result.failures)}")
    if result.errors:
        print(f"  Errors:   {len(result.errors)}")
    print(f"{'='*65}")
    return result.wasSuccessful()


if __name__ == "__main__":
    verbose = "-v" in sys.argv
    pattern = None
    for arg in sys.argv[1:]:
        if not arg.startswith("-"):
            pattern = arg
    ok = run_suite(verbosity=2 if verbose else 1, pattern=pattern)
    sys.exit(0 if ok else 1)
