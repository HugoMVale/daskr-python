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
# libdaskr.2.dylib, daskr-2.dll); the copy in the package has a stable one. The subproject install is skipped (see pyproject.toml).
custom_target(
  'daskr_shared_copy',
  command: [python, copy_file, daskr_lib, '@OUTPUT@'],
  output: daskr_so_name,
  install: true,
  install_dir: pkg_dir,
)

# The license of DASKR requires that it accompanies binary distributions
custom_target(
  'license_daskr',
  command: [
    python,
    copy_file,
    meson.project_source_root() / 'subprojects' / 'daskr' / 'original' / 'LICENSE',
    '@OUTPUT@',
  ],
  output: 'LICENSE-DASKR',
  install: true,
  install_dir: pkg_dir,
)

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
