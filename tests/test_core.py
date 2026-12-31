import unittest,tempfile,json
from pathlib import Path
from linguacollapse.common import *
from linguacollapse.data import parse_mkqa,qald_questions
from linguacollapse.scoring import *
from linguacollapse.runner import prompt_text
class Tests(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(parse_response('["New York", "Paris"]'),(["New York","Paris"],"strict"))
        self.assertEqual(parse_response('Here: ["Paris"]'),(["Paris"],"recovered"))
        self.assertEqual(parse_response('bad'),([],"invalid"))
        self.assertEqual(parse_response('[]'),([],"strict"))
        self.assertEqual(parse_response('["A"] ["B"]'),([],"invalid"))
    def test_aliases_not_separate_facts(self):
        q={"facts":[{"id":"answer","aliases":{"en":["New York","NYC"],"ru":["Нью-Йорк"]}}]}
        s=score(["NYC","New York"],q,"en")
        self.assertEqual(s["tp"],1);self.assertEqual(s["n_gold"],1);self.assertEqual(s["precision"],.5)
        self.assertEqual(score(["Нью-Йорк"],q,"en",True)["f1"],1)
        self.assertEqual(score(["Нью-Йорк"],q,"en")["f1"],0)
    def test_votes(self):
        a=[["A","B"],["A","C"],["A"]]
        self.assertEqual(combine(a,"majority"),["A"])
        self.assertEqual(set(combine(a,"union")),{"A","B","C"})
        self.assertEqual(combine([["B"],["A"]],"plurality",single=True),["A"])
    def test_mkqa(self):
        row={"example_id":123,"queries":{"en":"Q","ru":"В"},"answers":{"en":[{"type":"entity","text":"X","aliases":["Y"]}],"ru":[{"type":"entity","text":"Х"}]}}
        q=parse_mkqa(row,["en","ru"]);self.assertEqual(len(q["facts"]),1)
        self.assertEqual(q["facts"][0]["aliases"]["en"],["X","Y"])
    def test_qald(self):
        row={"id":1,"question":[{"language":"en","string":"List"},{"language":"zh","string":"列出"}],"answers":[{"results":{"bindings":[{"x":{"value":"http://www.wikidata.org/entity/Q1"}},{"x":{"value":"http://www.wikidata.org/entity/Q2"}}]}}]}
        q=qald_questions(row,["en","zh_cn"]);self.assertEqual(q["entity_ids"],["Q1","Q2"])
        row["answers"][0]["results"]["bindings"].append({"x":{"value":"hello"}});self.assertIsNone(qald_questions(row,["en","zh_cn"]))
    def test_no_gold_in_prompt(self):
        q={"questions":{"en":"test","ru":"тест"},"task":"multi","facts":[{"aliases":{"en":["SECRET_GOLD"]}}]}
        j={"lang":"ru","mode":"english","prompt":0};self.assertNotIn("SECRET_GOLD",prompt_text(q,j))
    def test_split(self):
        rows=[{"qid":str(i),"dataset":"a"} for i in range(10)]
        x=split_questions(rows,42);self.assertEqual(sum(r["split"]=="dev" for r in x),2)
if __name__=="__main__":unittest.main()
