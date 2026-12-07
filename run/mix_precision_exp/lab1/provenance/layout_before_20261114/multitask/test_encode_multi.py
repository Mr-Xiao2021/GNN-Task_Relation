"""CPU integration checks for task paths, aligned chunks and interrupted encoding."""
from collections import Counter
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('multi_encode', HERE / 'encode.py')
encode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(encode)
calls = Counter()
control = {'fail': False, 'a4_calls': 0}


class Config:
    _name_or_path = 'test-st'

    def to_dict(self):
        return {'dim': 3}


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(3, dtype=torch.float32))
        self.config = Config()
        self.precision = 32
        self.controller = None


class Tokenizer:
    special_tokens_map = {'pad_token': '[PAD]'}
    padding_side = 'right'
    truncation_side = 'right'
    model_max_length = 500

    def get_vocab(self):
        return {'[PAD]': 0, 'token': 1}


class Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Backbone()
        self.tokenizer = Tokenizer()


class Encoder:
    def __init__(self, params):
        self.model = Wrapper()
        self.max_length = 500
        self.batch_size = params.llm_b_size

    def encode(self, texts):
        bit = self.model.model.precision
        calls[('encode', bit)] += 1
        if bit == 4:
            control['a4_calls'] += 1
            if control['fail'] and control['a4_calls'] == 2:
                raise RuntimeError('intentional interrupted chunk')
        values = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start+self.batch_size]
            # Include batch-dependent padding length to catch changed batch boundaries.
            pad = max(map(len, batch))
            values.extend([[len(text), bit, pad] for text in batch])
            controller = self.model.model.controller
            if controller is not None and controller.record_cost:
                controller.cost['macs'] += len(batch) * 4
        return torch.tensor(values, dtype=torch.float32)

    def flush_model(self):
        calls['flush'] += 1
        self.model = None


def setup_inference(params):
    calls['setup'] += 1
    return torch.device('cpu'), Encoder(params)


class Quantizer:
    def __init__(self, model):
        self.model = model
        model.controller = self
        self.cost = Counter()
        self.record_cost = False

    def make_state(self, statistics, abits, wbits):
        calls['make_state'] += 1
        return {'abits': abits, 'wbits': wbits, 'scale': statistics['scale']}

    def configure(self, state):
        self.model.precision = state['abits']


def calibrate(encoder, quantizer, texts, node_ids):
    calls['calibrate'] += 1
    assert node_ids.tolist() == list(range(len(texts[0])))
    corpus = [text for group in texts for text in group]
    assert len(corpus) == sum(len(group) for group in texts)
    encoder.encode(corpus)
    encoder.encode(corpus)
    return {'scale': torch.tensor(1.0)}


for name, attributes in {
    'models.heat_quant': {'STQuantizer': Quantizer},
    'run.eval.eval_utils': {'setup_inference': setup_inference},
    'run.qat.experiment': {'calibrate': calibrate},
}.items():
    module = ModuleType(name)
    vars(module).update(attributes)
    sys.modules[name] = module


def fixtures(task_name):
    fields = ('node_text_feat', 'edge_text_feat', 'noi_node_text_feat',
              'class_node_text_feat', 'prompt_edge_text_feat')
    if task_name == 'wn18rr':
        fields = (fields[0], fields[1], fields[3], fields[4], fields[2])
    groups = [['a', 'bbbb', 'cc', 'dddddd', 'eee', 'f', 'ggggg'],
              ['edge'], ['first', 'second'], ['class 0', 'class 1'], ['prompt']]
    params = SimpleNamespace(task=task_name, llm_name='ST', device='cpu', emb_dim=3,
                             seed=1, llm_b_size=2, encode_chunk_size=3)
    task = SimpleNamespace(task=task_name, graph=SimpleNamespace(num_nodes=7),
                           fields=fields, texts=groups)
    return params, task


def validate_result(result, params, task):
    assert set(result) == set(encode.DEFAULT_PRECISIONS)
    for precision, payload in result.items():
        bits = encode.PRECISIONS[precision][0]
        original = Encoder(params)
        original.model.model.precision = bits
        for texts, features in zip(task.texts, payload['features']):
            assert torch.equal(features, original.encode(texts))
        assert payload['fields'] == list(task.fields)
        assert payload['task'] == task.task
        if precision != 'fp32':
            assert payload['metadata']['encoding_cost']['macs'] == sum(map(len, task.texts))*4


def main():
    with tempfile.TemporaryDirectory(prefix='multi-encode-check-') as directory:
        root = Path(directory)
        for task_name in encode.SUPPORTED_TASKS:
            params, task = fixtures(task_name)
            result = encode.encode_all(params, task, root)
            validate_result(result, params, task)
            assert not (root/'a10w8'/task_name.split('_')[0]/f'{task_name}.pt').exists()
        print('PASS six tasks, KG field order, three default precisions, batch-equivalent chunks')

        params, task = fixtures('cora_link')
        before = calls.copy()
        reused = encode.encode_all(params, task, root)
        assert calls['calibrate'] == before['calibrate']
        assert calls[('encode', 32)] == before[('encode', 32)]
        assert calls[('encode', 8)] == before[('encode', 8)]
        validate_result(reused, params, task)
        task.texts[0][0] = 'changed'
        try:
            encode.encode_all(params, task, root)
            raise AssertionError('mismatched text accepted')
        except ValueError as error:
            assert 'identity mismatch' in str(error)
        task.texts[0][0] = 'a'
        print('PASS complete reuse and changed-text rejection')

    with tempfile.TemporaryDirectory(prefix='multi-encode-interrupt-') as directory:
        root = Path(directory)
        params, task = fixtures('wn18rr')
        control.update(fail=True, a4_calls=0)
        try:
            encode.encode_all(params, task, root)
            raise AssertionError('expected interruption')
        except RuntimeError as error:
            assert 'intentional interrupted chunk' in str(error)
        state_path = root/'a4w4/wn18rr/wn18rr_quant_state.pt'
        state_hash = encode._file_hash(state_path)
        before = calls.copy()
        control['fail'] = False
        events = []
        result = encode.encode_all(params, task, root, events.append)
        assert encode._file_hash(state_path) == state_hash
        assert calls['calibrate'] == before['calibrate']
        assert calls['make_state'] == before['make_state']
        assert any(event.get('chunk_reused') for event in events)
        validate_result(result, params, task)
        with state_path.open('ab') as stream:
            stream.write(b'tamper')
        try:
            encode.encode_all(params, task, root)
            raise AssertionError('mismatched state accepted')
        except ValueError as error:
            assert 'quantization state' in str(error)
        assert not list(root.rglob('*.tmp'))
        assert calls['setup'] == calls['flush']
        print('PASS interrupted chunk recovery, frozen state reuse, full cost accounting, state tamper rejection')


if __name__ == '__main__':
    main()
