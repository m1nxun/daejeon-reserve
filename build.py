import json
m = open('model.json').read()
t = open('template.html').read()
open('index.html', 'w').write(t.replace('__MODEL__', m))
print('index.html', len(t) + len(m))
