import subprocess
import sys

subprocess.run(['git', 'clone', 'https://github.com/nmpogg/gallery-gap-sbir'], check=True)
subprocess.run(['git', 'checkout', '8866a0c'], cwd='gallery-gap-sbir', check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'],
               cwd='gallery-gap-sbir', check=True)
subprocess.run([sys.executable, '-m', 'experiments.verify_e2e'], cwd='gallery-gap-sbir', check=True)
