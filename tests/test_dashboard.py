import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.features import build_features, signals, RAW
from dashboard.model_service import DATA, RESULTS, ROOT, load_model, classify, predict
from dashboard.shap_service import shap, explain, global_values
from dashboard.business import simulate


class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe, cls.t, cls.metrics = load_model()
        cls.df = pd.read_csv(DATA, index_col="UDI")
        cls.x = build_features(cls.df.rename(columns=RAW))
        cls.ref = pd.read_csv(RESULTS / "test_predictions.csv", index_col=0, float_precision="round_trip")

    def test_replay(self):
        test = self.x.loc[self.ref.index]
        scores, pred = predict(self.pipe, test, self.t)
        np.testing.assert_array_equal(scores, self.ref.score)
        np.testing.assert_array_equal(pred, self.ref.predicted)
        self.assertEqual(len(scores), 2000)
        self.assertEqual(self.pipe[0].transform(test).shape, (2000, 11))
        self.assertEqual(self.t, 0.23884007031558036)
        for grade in "LMH":
            row = test[test.Type == grade].iloc[:1]
            self.assertEqual(predict(self.pipe, row, self.t)[0][0], self.ref.loc[row.index[0], "score"])

    def test_boundary(self):
        t = self.t
        np.testing.assert_array_equal(classify(np.array([0,np.nextafter(t,0),t,np.nextafter(t,1),1]),t),
                                      [False,False,True,True,True])

    def test_model_guard(self):
        with patch("dashboard.model_service.MODEL", ROOT / "README.md"):
            with self.assertRaisesRegex(ValueError, "해시"):
                load_model()
        with patch("dashboard.model_service.MODEL", ROOT / "missing-test-model.joblib"):
            with self.assertRaises(FileNotFoundError):
                load_model()

    def test_features(self):
        flags = pd.DataFrame([signals(row) for row in self.x.itertuples()])
        for k in ["HDF","PWF","OSF"]:
            np.testing.assert_array_equal(flags[k], self.df[k])
        for field, bad in [("Type","X"), ("RPM",np.inf), ("Wear",-1), ("Torque",np.nan)]:
            with self.assertRaises(ValueError):
                build_features(self.x.iloc[:1].assign(**{field:bad}))

    def test_shap(self):
        z, values, imp = global_values(self.pipe, self.x)
        ex = shap.TreeExplainer(self.pipe[-1])
        np.testing.assert_allclose(values.sum(axis=1)+ex.expected_value[1], self.ref.score, atol=1e-10)
        for i in [0,1,2]:
            base, parts = explain(ex, self.pipe, self.x.loc[z.index[[i]]], self.ref.score.iloc[i])
            np.testing.assert_allclose(parts, values.iloc[i], atol=1e-10)

    def test_cost(self):
        args = (500,.034,500,800,50,self.metrics["recall"],self.metrics["fpr"])
        for pct, cost in [(.5,13200),(.75,8325),(1,3450),(0,22950)]:
            result = simulate(*args,pct)
            self.assertEqual(result["after"],cost)
            self.assertEqual(result["annual"],12*(22100-cost))
        r = simulate(500,0,500,800,50,1,.1,1)
        self.assertIsNone(r["ratio"])
        self.assertLess(r["saved"],0)
        self.assertEqual(simulate(500,.034,500,800,50,1,0,1)["false"],0)
        self.assertLess(simulate(500,.01,100,100,200,.5,.2,.5)["saved"],0)
        with self.assertRaises(ValueError):
            simulate(*args,1.1)

    def test_interface(self):
        at = AppTest.from_file(str(ROOT / "app.py"),default_timeout=60).run()
        def check():
            self.assertFalse(at.exception, at.exception)
            self.assertFalse(at.error, at.error)
            self.assertEqual(len(at.tabs),4)
            self.assertTrue(any("모델 점수 "+at.metric[-1].value in c.value for c in at.caption))
        check()
        old = at.metric[-1].value
        def widget(items,label):
            return next(w for w in items if w.label == label)
        at.radio[0].set_value("Box Plot").run()
        check()
        at.checkbox[0].uncheck().run()
        check()
        widget(at.selectbox,"제품 등급").set_value("H")
        widget(at.slider,"Torque [Nm]").set_value(75.).run()
        check()
        self.assertNotEqual(at.metric[-1].value,old)
        self.assertEqual(at.metric[-1].label,"점검 권고")
        for pct, amount in [(50,"13,200.0"),(75,"8,325.0"),(100,"3,450.0"),(0,"22,950.0")]:
            widget(at.slider,"예방정비 성공률 가정 (%)").set_value(pct).run()
            check()
            self.assertTrue(any(amount in el.value for el in at.markdown))
        widget(at.slider,"월 고장 발생 비율 (%)").set_value(0.).run()
        check()
        self.assertTrue(any("비율 산출 불가" in el.value for el in at.markdown))
        override = "가상 탐지율과 오탐률로 변경"
        widget(at.checkbox, override).check().run()
        check()
        widget(at.number_input, "가상 오탐률 (%)").set_value(10.).run()
        check()
        self.assertTrue(any("오탐 50건" in el.value for el in at.markdown))
        widget(at.checkbox, override).uncheck().run()
        check()
        self.assertTrue(any("오탐 2건" in el.value for el in at.markdown))


if __name__ == "__main__":
    unittest.main()
