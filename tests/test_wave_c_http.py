import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from wave_c_http import consume, summarize


def events(n=512, cached=0, finish='length', pred=512, accepted=5):
    messages = [dict(choices=[dict(delta={'role':'assistant'})]),
                dict(choices=[dict(delta={'content':'abc'})]),
                dict(choices=[dict(delta={}, finish_reason=finish)]),
                dict(choices=[], usage=dict(prompt_tokens=20, completion_tokens=n,
                                            prompt_tokens_details={'cached_tokens':cached}),
                     timings=dict(predicted_n=pred, draft_n=7, draft_n_accepted=accepted))]
    return [b'data: ' + json.dumps(m).encode() for m in messages] + [b'data: [DONE]']


class Protocol(unittest.TestCase):
    def parse(self, chunks):
        return consume(chunks, 0, iter([1.0, 3.0]).__next__)

    def test_strict(self):
        r = self.parse(events())
        self.assertEqual(r['ttft_s'], 1.0)
        self.assertEqual(r['decode_tps'], 511/2)
        self.assertEqual(r['output_sha256'], 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
        self.assertNotIn('abc', r.values())

    def test_incomplete(self):
        for chunks in [events()[:-1], events(n=511), events(cached=1), events(finish='stop'),
                       events(pred=510), events(accepted=8), events()[2:], events()[:3]+events()[-1:]]:
            with self.assertRaises(ValueError):
                self.parse(chunks)

    def test_full_wall(self):
        rows = [dict(self.parse(events()), start=0.01*i) for i in range(32)]
        rows[-1]['end'] = 3.2768
        result = summarize(rows, 0)
        self.assertEqual(result['tokens'], 16384)
        self.assertEqual(result['e2e_tps'], 5000)
        rows[0]['start'] = 3.1
        with self.assertRaises(ValueError):
            summarize(rows, 0)


if __name__ == '__main__':
    unittest.main()
