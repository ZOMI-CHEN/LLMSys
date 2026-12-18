"""Regression checks for the V1.2 migration and the book's generated samples."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from build_reference_lab import IMAGE_DIR, TARGET, dataset, serialized, static_assets
from estimate_communication import estimate as communication
from estimate_decode_workload import estimate as decode
from estimate_memory import estimate as memory
from estimate_model_flops import estimate as flops
from llmsys_common import ROOT, backbone, load_config
from run_reference_workload import workload
from verify_model_params import evaluate


class ReferenceModels(unittest.TestCase):
    def setUp(self):
        self.dense = backbone('dense')
        self.moe = backbone('moe')
        self.workloads = load_config('reference-workloads')['workloads']

    def test_locked_spec_parameters(self):
        spec = (ROOT / 'model-spec.md').read_text()
        for label, key in [
            (r'Backbone（含 N-gram 融合投影）', 'backbone_params_including_ngram_projection'),
            (r'激活Backbone参数', 'nominal_active_backbone_params'),
            (r'完整参数量', 'known_base_params'),
        ]:
            matches = re.search(r'^\| ' + label + r' \| ([\d,]+) \| ([\d,]+) \|$', spec, re.M)
            self.assertIsNotNone(matches)
            expected = tuple(int(item.replace(',','')) for item in matches.groups())
            self.assertEqual(tuple(evaluate(model)[key] for model in (self.dense,self.moe)), expected)
        for model in (self.dense,self.moe):
            ngram = evaluate(model)['ngram']
            self.assertEqual(ngram['projection_params'], 12_582_912)
            self.assertEqual(ngram['lookup_elements_per_token'], 2048)
            self.assertEqual(ngram['gate_params'], 0)

    def test_resident_state_and_precision(self):
        d = memory(self.dense,32768,1,'bf16','bf16')
        m = memory(self.moe,32768,1,'bf16','bf16')
        self.assertEqual(d['language_state_bytes'],206_045_184)
        self.assertEqual(d['language_cache_bytes']/2**30,2.19189453125)
        self.assertEqual(m['language_cache_bytes']/2**30,1.78125)
        self.assertEqual(m['cache_breakdown']['index_key_bytes'],96*2**20)
        self.assertEqual(memory(self.dense,32768,1,'bf16','fp8')['language_state_bytes'],
                         d['language_state_bytes'])

    def test_prefill_context_and_dsa_pair_counts(self):
        r = flops(self.moe,'prefill',32768,logits='last')
        self.assertEqual(r['logit_tokens'],1)
        self.assertEqual(r['causal_query_key_pairs'],536_887_296)
        self.assertEqual(r['dsa_selected_pairs_per_layer'],65_012_736)
        self.assertEqual(r['indexer_score_flops'],52_778_168_745_984)
        r = flops(self.moe,'prefill',2,past=2047,logits='last')
        self.assertEqual(r['dsa_selected_pairs_per_layer'],4096)
        self.assertEqual(r['causal_query_key_pairs'],4097)
        r = flops(self.moe,'decode',2047,output=2)
        self.assertEqual(r['dsa_selected_pairs_per_layer'],4096)
        self.assertEqual(r['causal_query_key_pairs'],4097)

    def test_decode_coverage_and_payload(self):
        r = decode(self.moe,32,32768,'bf16','bf16')
        self.assertAlmostEqual(r['expected_unique_routed_experts_per_layer'],223.54207068748792)
        self.assertEqual(r['cache_read_breakdown']['main_kv_bytes']/2**30,3.375)
        self.assertEqual(r['cache_read_breakdown']['index_key_bytes']/2**30,3)
        self.assertLess(r['weight_bytes_expected'],r['weight_bytes_max'])
        self.assertEqual(decode(self.moe,1,12,'bf16','bf16')['expected_unique_routed_experts_per_layer'],16)
        payload = communication(self.moe,32,'bf16',0.875,1,'bf16',True)
        self.assertEqual(payload['ep_one_direction_per_layer_bytes'],5.25*2**20)
        self.assertEqual(payload['ep_dispatch_payload_bytes'],48*5.25*2**20)

    def test_all_named_workloads_and_model_specific_context(self):
        for model in (self.dense,self.moe):
            results={wid:workload(wid,w,model,True) for wid,w in self.workloads.items()}
            self.assertEqual(set(results),{f'W{i:02}' for i in range(1,13)})
            self.assertEqual(results['W01']['processed_tokens'],10**12)
            self.assertEqual(results['W01']['global_token_batch'],4_194_304)
            self.assertEqual(max(row['seq'] for row in results['W05']),model['context_length'])
            self.assertEqual({row['batch'] for row in results['W05']},{1,8})
            self.assertEqual(results['W08']['turns'],10)
            self.assertEqual(results['W09']['input_tokens']['backbone_input_tokens'],4352)
            self.assertEqual(results['W11']['joint_tokens'],108256)
            self.assertAlmostEqual(results['W11']['total_flops']/1e15,473.12280239682354)

    def test_formal_figures_match_layer_and_router_counts(self):
        from xml.etree.ElementTree import parse

        def labels(name):
            graph = parse(IMAGE_DIR / name)
            return ' '.join(cell.get('value', '') for cell in graph.iter('mxCell'))

        dense = labels('reference-dense.drawio')
        moe = labels('reference-moe.drawio')
        self.assertIn(f"Transformer Block × {self.dense['layers']}",dense)
        self.assertIn(f"Transformer Block × {self.moe['layers']}",moe)
        ffn = self.moe['ffn']
        self.assertIn(f"Top-{ffn['top_k']} / {ffn['routed_experts']} Experts",moe)
        self.assertIn(f"Top-{self.moe['attention']['indexer']['top_k']}",moe)
        self.assertIn(f"× {load_config('llmsys-video')['dit']['layers']}",labels('reference-video.drawio'))

    def test_browser_payload_current_and_views_share_calculators(self):
        self.assertEqual(TARGET.read_text(),serialized())
        data = dataset()
        for path, content in static_assets(data).items():
            self.assertEqual(path.read_text(), content)
        idx=data['routing']['batches'].index(32)
        browser=data['routing']['curves'][16][idx]
        source=decode(self.moe,32,32768,'bf16','bf16')
        self.assertEqual(browser['weights'],source['weight_bytes_expected'])
        self.assertEqual(data['cache']['precisions']['bf16']['dense'][-1],None)
        index = data['cache']['lengths'].index(32768)
        cache = data['cache']['precisions']['bf16']
        self.assertEqual(cache['moe_reads'][index], 204 * 2**20)
        self.assertEqual(cache['dense_reads'][index], sum(cache['dense'][index].values()))
        for pool, samples in data['routing']['variants'].items():
            row = samples[16][idx]
            self.assertAlmostEqual(row['experts'], pool * (1 - (1 - 16/pool)**32))
            self.assertEqual(row['dispatch'], browser['dispatch'])
        i=data['video']['durations'].index(5)
        self.assertEqual(data['video']['curves']['720p'][24][30][i]['total'],
                         workload('W11',self.workloads['W11'],self.dense,True)['total_flops'])


if __name__ == '__main__':
    unittest.main()
