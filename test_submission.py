import unittest
import pandas as pd
from check_submission import validate

class Checks(unittest.TestCase):
    def test_schema_and_values(self):
        s = pd.DataFrame([[1, 0.2, 0.3, 0.5], [2, 0.2, 0.3, 0.5]],columns=['id', 'winner_model_a', 'winner_model_b', 'winner_tie'])
        validate(s,s)
        for bad in (s.iloc[::-1],s.iloc[:1],s.assign(id=1),s.drop(columns='id'),
                    s.assign(winner_model_a=.6),s.assign(winner_model_a=float('nan'))):
            with self.assertRaises(ValueError):
                validate(bad,s)
