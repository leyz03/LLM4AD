"""The DeepSeek provider: which .env group is used and what is sent. No network."""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

from llm4ad.method.hypoevo.runtime import BudgetedLLM
from llm4ad.tools.llm import llm_api_https
from llm4ad.tools.llm.llm_api_https import HttpsApi
from run_experiment import load_env

ENV = 'LLM_MODEL="qwen"\nLLM_API_KEY="qwen-key"\nLLM_BASE_URL="https://dashscope.example/v1"\n'
DASHSCOPE = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
DEEPSEEK = '# deepseek v4\nLLM_MODEL="deepseek-v4.1-flash"\nLLM_API_KEY="ds-key"\nLLM_BASE_URL="https://ds.example/v1"\n'


@pytest.fixture(autouse=True)
def clean_env():
    saved = dict(os.environ)
    for name in list(os.environ):
        if name.startswith(('LLM_', 'LLM4AD_API_')):
            del os.environ[name]
    yield
    os.environ.clear()
    os.environ.update(saved)


def api_settings():
    return tuple(os.environ.get(f'LLM4AD_API_{n}') for n in ('KEY', 'MODEL', 'BASE_URL'))


@pytest.mark.parametrize('separator', ['', '\n'])
def test_first_group_is_the_default(tmp_path, separator):
    (tmp_path / '.env').write_text(ENV + separator + DEEPSEEK)
    load_env(tmp_path / '.env')
    assert api_settings() == ('qwen-key', 'qwen', 'https://dashscope.example/v1')


@pytest.mark.parametrize('separator', ['', '\n'])
def test_provider_replaces_every_setting(tmp_path, separator):
    (tmp_path / '.env').write_text(ENV + separator + DEEPSEEK)
    load_env(tmp_path / '.env')  # as if the default group had been loaded before
    load_env(tmp_path / '.env', 'deepseek')
    assert api_settings() == ('ds-key', 'deepseek-v4.1-flash', 'https://ds.example/v1')


@pytest.mark.parametrize('text', [
    ENV,  # no such group
    ENV + 'LLM_MODEL=deepseek-v4-pro\n',  # no key or URL of its own
    'LLM_MODEL=deepseek-v4-pro\nLLM_BASE_URL=https://ds.example\n\nLLM_API_KEY=other\nLLM_MODEL=qwen\nLLM_BASE_URL=u\n',
    DEEPSEEK + DEEPSEEK,  # ambiguous
])
def test_unclear_provider_group_is_an_error(tmp_path, text):
    (tmp_path / '.env').write_text(text)
    with pytest.raises(ValueError, match='exactly one group'):
        load_env(tmp_path / '.env', 'deepseek')
    assert api_settings() == (None, None, None)


class FakeConnection:
    sent, message, finish = [], {'content': 'ok'}, 'stop'

    def __init__(self, host, timeout):
        self.host = host

    def request(self, method, path, payload, headers):
        FakeConnection.sent.append((self.host, path, json.loads(payload)))

    def getresponse(self):
        return self

    status = 200

    def read(self):
        return json.dumps({'choices': [{'message': self.message, 'finish_reason': self.finish}],
                           'usage': {'total_tokens': 3}}).encode()

    def close(self):
        pass


@pytest.fixture
def connection(monkeypatch):
    monkeypatch.setattr(llm_api_https.http.client, 'HTTPSConnection', FakeConnection)
    monkeypatch.setattr(FakeConnection, 'sent', [])
    return FakeConnection


@pytest.mark.parametrize('thinking, kind', [(False, 'disabled'), (True, 'enabled')])
def test_deepseek_request(connection, thinking, kind):
    HttpsApi('https://api.deepseek.com', 'k', 'deepseek-v4-pro', enable_thinking=thinking).draw_sample('hi')
    host, path, body = connection.sent[0]
    assert (host, path) == ('api.deepseek.com', '/chat/completions')
    assert body['thinking'] == {'type': kind} and 'enable_thinking' not in body


def test_other_endpoints_are_sent_what_they_were(connection):
    HttpsApi(DASHSCOPE, 'k', 'deepseek-v4-pro', enable_thinking=False).draw_sample('hi')
    HttpsApi('api.openai.com', 'k', 'm').draw_sample('hi')
    (_, path, body), (_, bare_path, bare_body) = connection.sent
    assert path == '/compatible-mode/v1/chat/completions'
    assert body['enable_thinking'] is False and 'thinking' not in body
    assert bare_path == '/v1/chat/completions' and not {'thinking', 'enable_thinking'} & set(bare_body)


def test_cut_reply_is_an_empty_string_and_visible_in_the_trace(connection, monkeypatch, tmp_path):
    monkeypatch.setattr(connection, 'message', {'content': None, 'reasoning_content': 'long'})
    monkeypatch.setattr(connection, 'finish', 'length')
    llm = BudgetedLLM(HttpsApi('api.deepseek.com', 'k', 'm', do_auto_trim=False), 1, tmp_path / 'trace.jsonl')
    assert llm.draw_sample('hi') == ''
    assert json.loads((tmp_path / 'trace.jsonl').read_text())['finish_reason'] == 'length'
