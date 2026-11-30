from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
from src.generator import OllamaGenerator
from tests import test_runtime_recovery as runtime_helpers
from compare_cross_document_evidence import request_answer
from compare_evidence_policies import model_input


class ServiceRecoveryTests(unittest.TestCase):
    def test_real_client_uses_finite_default_and_custom_timeout(self):
        with patch('src.generator.Client') as client:
            OllamaGenerator()
            self.assertEqual(client.call_args.kwargs['timeout'],300.0)
            OllamaGenerator(request_timeout=12.5)
            self.assertEqual(client.call_args.kwargs['timeout'],12.5)

    def test_nonpositive_or_nonfinite_timeouts_are_rejected(self):
        for value in (0,-1,float('nan'),float('inf'),True,None,'300'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                OllamaGenerator(request_timeout=value,client=Mock())

    def test_interactive_program_recovers_after_timeout_or_broken_transport(self):
        for error in (httpx.ReadTimeout('delayed response'),
                      httpx.RemoteProtocolError('interrupted response')):
            with self.subTest(error=type(error).__name__):
                client=Mock()
                client.generate.side_effect=[error,SimpleNamespace(response='Recovered [Page 1].')]
                helper=runtime_helpers.RuntimeRecoveryTests()
                status,output=helper.run_session(['first question','second question',''],
                    generator=OllamaGenerator(client=client))
                self.assertEqual(status,0)
                self.assertEqual(client.generate.call_count,2)
                self.assertIn('Generation failed:',output)
                self.assertIn('try this question again',output)
                self.assertIn('Recovered [Page 1].',output)
                self.assertNotIn('Traceback',output)

    def test_evaluation_retains_timeout_and_accepts_the_next_result(self):
        item=model_input('Explain the method?',[
            {'page_number':1,'chunk_index':1,'text':'Supported method.'}],'top3')
        client=Mock()
        client.generate.side_effect=[httpx.ReadTimeout('delayed response'),
            SimpleNamespace(response='Supported [Page 1].',prompt_eval_count=50,
                            eval_count=10,done_reason='stop')]
        failed=request_answer(client,item)
        self.assertIn('ReadTimeout',failed['error'])
        self.assertEqual(failed['sources'],item['sources'])
        successful=request_answer(client,item)
        self.assertNotIn('error',successful)
        self.assertEqual(successful['raw_answer'],'Supported [Page 1].')
