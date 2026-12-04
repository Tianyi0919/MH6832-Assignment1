"""Independent checks of the MDP, algorithms, and saved experimental evidence."""
import itertools
import json
import unittest
import numpy as np
from common import (Model, MENU, GRID, L, H, D, P, UP, DOWN, M, GAMMA,
                    X0_INDEX, RESULTS, output_json, metadata)
from task1 import solve as vi
from task2 import solve as pi
from task3 import train


class CorrectnessChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Model()

    def test_market_constraints_and_risk_tradeoff(self):
        self.assertGreaterEqual(D, 10)
        self.assertEqual(len(set(P)), D)
        self.assertTrue(np.all((P>0)&(P<1)))
        self.assertTrue(np.all(UP>0))
        self.assertTrue(np.all((DOWN>-1)&(DOWN<0)))
        self.assertTrue(np.all(MENU>=0))
        self.assertTrue(np.all(MENU.sum(axis=1)>0))
        self.assertLessEqual(MENU.sum(axis=1).min(), L)
        data = metadata()
        self.assertGreater(data['portfolio_mean'][1], data['portfolio_mean'][0])
        self.assertGreater(data['portfolio_variance'][1], data['portfolio_variance'][0])
        self.assertLessEqual(MENU[1].sum(), GRID[X0_INDEX])

    def test_independent_scalar_enumeration(self):
        # Enumerate stock outcomes independently of Model.bits, including exits.
        model = self.model
        for wealth, action in [(20, 0), (20, 2), (40, 3), (50, 4), (64, 3)]:
            reward, transition, low, high = 0., np.zeros(M), 0., 0.
            for bits in itertools.product([False, True], repeat=D):
                prob = 1.
                change = 0.
                for i, up in enumerate(bits):
                    prob *= P[i] if up else 1-P[i]
                    change += MENU[action,i]*(UP[i] if up else DOWN[i])
                y = wealth+change
                if abs(y-round(y))<1e-10:
                    y = float(round(y))
                reward += prob*(1-np.exp(-.03*y))
                if y<L:
                    low += prob
                elif y>=H:
                    high += prob
                else:
                    transition[int(np.floor(y))-L] += prob
            s = wealth-L
            np.testing.assert_allclose(reward, model.reward[s,action], atol=1e-13)
            np.testing.assert_allclose(transition, model.transition[s,action], atol=1e-13)
            np.testing.assert_allclose([low,high], [model.lower[s,action],model.upper[s,action]], atol=1e-13)
        np.testing.assert_allclose(model.transition.sum(axis=2)+model.lower+model.upper, 1., atol=1e-13)

    def test_reachability_and_forced_exit(self):
        # Three up weeks for stock 10 under A4: 40 -> 51 -> 62 -> High.
        s = X0_INDEX
        for _ in range(3):
            self.assertIn(3, self.model.actions[s])
            s = self.model.next_outcome[s,3,-1]
        self.assertEqual(s,M)
        # Every feasible action strictly decreases the grid state on all-down.
        for s in range(M):
            for a in self.model.actions[s]:
                self.assertLess(self.model.next_outcome[s,a,0], s)

    def test_dynamic_programming_agreement(self):
        r1,r2 = vi(self.model),pi(self.model)
        np.testing.assert_allclose(r1['value'],r2['value'],atol=2e-9,rtol=0)
        self.assertLess(r2['bellman_residual'],1e-11)
        self.assertTrue(np.all(np.diff(r1['history_x0'])>=-1e-12))
        self.assertTrue(np.all(np.diff(r2['history_x0'])>=-1e-12))
        for s,a in enumerate(r2['greedy']):
            self.assertIn(a,self.model.actions[s])

    def test_first_visit_discount_and_terminal_reward(self):
        class RepeatedPairEpisode:
            seed = 1
            actions = [np.array([0]) for _ in range(M)]
            cursor = 0
            def step(self, s, a):
                self.cursor += 1
                return [(X0_INDEX,1.),(X0_INDEX+1,2.),(-1,3.)][self.cursor-1]
        result = train(RepeatedPairEpisode(), 'on-policy', 0., 1, [], 2)
        self.assertEqual(result['counts'][X0_INDEX][0],1)
        self.assertEqual(result['counts'][X0_INDEX+1][0],1)
        self.assertAlmostEqual(result['q'][X0_INDEX][0],1+GAMMA*2+GAMMA**2*3)
        self.assertEqual(result['q'][X0_INDEX+1][0],3.)
        self.assertEqual(result['counts'][0][0],0)

    def test_saved_frozen_evaluations_and_fresh_tests(self):
        data = json.loads((RESULTS/'task3.json').read_text())
        for r in data['runs']:
            for snap in r['snapshots']:
                policy = self.model.policy_matrix(np.array(snap['greedy']),r['epsilon'])
                np.testing.assert_allclose(policy.sum(axis=1),1.)
                self.assertTrue(np.all(policy[~self.model.feasible]==0))
                value,residual = self.model.evaluate(policy)
                self.assertLess(residual,1e-11)
                self.assertAlmostEqual(value[X0_INDEX],snap['value_x0'],places=11)
                self.assertGreaterEqual(snap['gap'],-1e-10)
        self.assertEqual(data['table2'][0]['episodes'],data['table2'][1]['episodes'])
        for row in data['table2']:
            r = next(r for r in data['runs'] if r['kind']==row['kind'])
            exact = r['exact_final_exit']
            self.assertAlmostEqual(row['lower_fraction']+row['upper_fraction'],1.)
            self.assertLess(abs(row['mean_weeks']-exact['mean_weeks']),5*row['weeks_se'])
            self.assertLess(abs(row['mean_return']-r['snapshots'][-1]['value_x0']),5*row['return_se'])


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CorrectnessChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    output_json('verification.json', {'successful':result.wasSuccessful(),'tests_run':result.testsRun,
                                      'failures':len(result.failures),'errors':len(result.errors)})
    output_json('market.json',metadata())
    raise SystemExit(0 if result.wasSuccessful() else 1)
