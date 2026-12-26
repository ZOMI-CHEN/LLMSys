"""Bundle both HTML entry points, data and offline reproduction checks."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent


def package():
    with ZipFile(HERE / 'scale-up.zip', 'w') as archive:
        def add(name, body):
            archive.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)

        for name in ('check.js', 'check.py', 'eight.js', 'link.js', 'link-check.json', 'lab.css',
                     'parameters.json', 'results.js', 'simulate.py', 'view.js', 'scale.js'):
            add(name, (HERE/name).read_bytes())
        add('simulation.css', (HERE.parents[3]/'assets/simulation.css').read_bytes())
        page = (HERE/'lab.html').read_text().replace('../../../../assets/', '')
        download = '<a href="scale-up.zip" download>离线实验包</a>'
        add('lab.html', page.replace(download, '<a href="fabric.html">实验二</a>'))
        second = page.replace(download, '<a href="lab.html">实验一</a>')
        add('fabric.html', second.replace('<main>', '<main data-fabric="true">'))
        readme = (HERE/'README.md').read_text().replace('[离线实验包](scale-up.zip)', '离线实验包')
        add('README.md', readme.replace('lab.html?fabric', 'fabric.html').replace('lab.html?eight','lab.html'))


if __name__ == '__main__':
    package()
