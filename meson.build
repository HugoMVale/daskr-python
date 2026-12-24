project(
  'daskr',
  ['fortran'],
  version : '0.1.0',
  meson_version: '>=1.5.0',
  default_options: [
    'buildtype=release',
    'b_ndebug=if-release',
    'daskr:build_shared=true',
    'daskr:build_examples=false',
    'daskr:build_tests=false',
  ],
)

python = import('python').find_installation(pure: false)
copy_file = ['-c', 'import shutil, sys; shutil.copy2(sys.argv[1], sys.argv[2])']
pkg_dir = python.get_install_dir() / 'daskr'

daskr_lib = subproject('daskr').get_variable('daskr_lib')

if host_machine.system() == 'windows'
  daskr_so_name = 'daskr.dll'
elif host_machine.system() == 'darwin'
  daskr_so_name = 'libdaskr.dylib'
else
  daskr_so_name = 'libdaskr.so'
endif

# The file name of the shared library has the ABI version (libdaskr.so.2,
# libdaskr.2.dylib, daskr-2.dll); the copy in the
# package has a stable one. The subproject install is skipped (see pyproject.toml).
custom_target(
  'daskr_shared_copy',
  command: [python, copy_file, daskr_lib, '@OUTPUT@'],
  output: daskr_so_name,
  install: true,
  install_dir: pkg_dir,
)

# Licenses of the code compiled into the library. The licenses of DASKR and SPARSKIT (LGPL)
# require that they, and a notice, accompany binary distributions.
subproject_dir = meson.project_source_root() / 'subprojects' / 'daskr'
foreach license : [
  ['LICENSE', subproject_dir / 'LICENSE'],
  ['LICENSE-DASKR', subproject_dir / 'original' / 'LICENSE'],
  ['LICENSE-SPARSKIT', subproject_dir / 'LICENSE-SPARSKIT'],
  ['NOTICE.md', subproject_dir / 'NOTICE.md'],
]
  custom_target(
    'daskr_' + license[0].to_lower().underscorify(),
    command: [python, copy_file, license[1], '@OUTPUT@'],
    output: license[0],
    install: true,
    install_dir: pkg_dir,
  )
endforeach

python.install_sources(
  [
    'src/daskr/__init__.py',
    'src/daskr/_callbacks.py',
    'src/daskr/_codes.py',
    'src/daskr/_errors.py',
    'src/daskr/_native.py',
    'src/daskr/_options.py',
    'src/daskr/_solve.py',
    'src/daskr/_solver.py',
    'src/daskr/py.typed',
  ],
  subdir: 'daskr',
)
