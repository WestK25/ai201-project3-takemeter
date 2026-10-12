from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xml.etree.ElementTree as ET
from takemeter.common import ROOT, save_json, sha256

if __name__ == '__main__':
    path=ROOT/'evidence/pytest.xml'; tree=ET.parse(path)
    cases=tree.findall('.//testcase')
    failed=sum(c.find('failure') is not None for c in cases)
    errors=sum(c.find('error') is not None for c in cases)
    skipped=sum(c.find('skipped') is not None for c in cases)
    passed=len(cases)-failed-errors-skipped
    result={'status':'PASS' if not failed and not errors and passed else 'FAIL',
            'passed':passed,'failed':failed,'errors':errors,'skipped':skipped,'total':len(cases),
            'command':'python -m pytest -q --junitxml=evidence/pytest.xml', 'junit_sha256':sha256(path)}
    save_json(ROOT/'evidence/pytest_results.json',result)
    print(result)
