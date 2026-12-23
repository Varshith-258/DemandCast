"""Run: python -m unittest -v"""
import json
import subprocess
import unittest
from pathlib import Path
import numpy as np
from forecast import (make_series, features, fit, calibrate, backtest, training_examples, metrics,
                      predict_row, naive, TRAIN_END, CAL_ORIGINS, TEST_ORIGINS, HORIZON, N)

class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=make_series("coffee")
        cls.model=fit(cls.s)
        cls.widths=calibrate(cls.s,cls.model)

    def test_split_boundaries(self):
        self.assertEqual(TRAIN_END,CAL_ORIGINS[0])
        self.assertLessEqual(CAL_ORIGINS[-1]+HORIZON,TEST_ORIGINS[0])
        self.assertLess(TEST_ORIGINS[-1]+HORIZON,N)
        self.assertTrue(all(b-a==HORIZON for a,b in zip(TEST_ORIGINS,TEST_ORIGINS[1:])))

    def test_training_cutoff(self):
        x,y,targets=training_examples(self.s)
        self.assertEqual(len(x),len(y))
        self.assertLessEqual(int(targets.max()),TRAIN_END)

    def test_no_future_leakage(self):
        origin=TEST_ORIGINS[1]; t=origin+21
        changed=dict(self.s,units=self.s["units"].copy())
        changed["units"][origin+1:]+=100000
        self.assertEqual(features(self.s,origin,t),features(changed,origin,t))
        self.assertEqual(naive(self.s,origin,t),naive(changed,origin,t))

    def test_training_ignores_test_actuals(self):
        changed=dict(self.s,units=self.s["units"].copy())
        changed["units"][TRAIN_END+1:]+=10000
        x,y,_=training_examples(self.s); x2,y2,_=training_examples(changed)
        np.testing.assert_array_equal(x,x2);np.testing.assert_array_equal(y,y2)

    def test_reproducible_data(self):
        np.testing.assert_array_equal(self.s["units"],make_series("coffee")["units"])

    def test_invalid_dates_rejected(self):
        for o,t in [(1,5),(40,40),(40,72),(N,N+1)]:
            with self.assertRaises(ValueError):features(self.s,o,t)

    def test_forecasts_only_known_values(self):
        origin=N-1
        for h in range(1,HORIZON+1):
            r=predict_row(self.s,self.model,self.widths,origin,h)
            self.assertIsNone(r["actual"]);self.assertGreaterEqual(r["lower"],0)
            self.assertLessEqual(r["lower"],r["prediction"])
            self.assertGreaterEqual(r["upper"],r["prediction"])

    def test_promotion_changes_predictions(self):
        o=N-1
        none=predict_row(self.s,self.model,self.widths,o,1,0)
        promo=predict_row(self.s,self.model,self.widths,o,1,1)
        self.assertGreater(promo["prediction"],none["prediction"])

    def test_metric_known_values(self):
        r=[{"actual":10,"prediction":8,"baseline":5,"lower":5,"upper":9},
           {"actual":20,"prediction":23,"baseline":25,"lower":19,"upper":25}]
        m=metrics(r)
        self.assertEqual(m["mae"],2.5);self.assertAlmostEqual(m["wape"],5/30)
        self.assertAlmostEqual(m["baseline_wape"],10/30);self.assertEqual(m["coverage"],.5)

    def test_test_actuals_and_baseline_improvement(self):
        rows=[r for fold in backtest(self.s,self.model,self.widths) for r in fold["rows"]]
        self.assertEqual(len(rows),140)
        m=metrics(rows)
        self.assertLess(m["wape"],m["baseline_wape"])
        self.assertGreaterEqual(m["coverage"],0);self.assertLessEqual(m["coverage"],1)

    def test_js_python_parity(self):
        result=subprocess.run(["node","test_model.cjs"],cwd=Path(__file__).parent,
                              check=True,capture_output=True,text=True)
        self.assertIn("84 planned forecasts",result.stdout)

if __name__=="__main__":unittest.main()
