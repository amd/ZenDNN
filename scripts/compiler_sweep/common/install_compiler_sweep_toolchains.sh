#!/usr/bin/env bash
# *******************************************************************************
# * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *******************************************************************************/
#
# Install, without root, the GCC and Clang compilers that the GCC and Clang
# compiler sweeps need but an Ubuntu 22.04 host does not package. Every
# compiler goes into one folder, and its bin/ gets the version-suffixed names
# the sweep scripts look for (gcc-14, g++-14, clang-17, clang++-17, ...).
#
# USAGE:
#
#     scripts/compiler_sweep/common/install_compiler_sweep_toolchains.sh COMPONENT...
#     source scripts/compiler_sweep/common/compiler_sweep_toolchains_env.sh   # then run the sweeps
#
#     COMPONENT   what it installs
#     gcc-14      GCC 14.4.0, built from the GNU release source
#     gcc-15      GCC 15.1.0, built from the GNU release source
#     clang-14    Ubuntu 22.04's clang-14 (14.0.0), the packages extracted
#     clang-17    LLVM 17.0.6 \
#     clang-18    LLVM 18.1.8  |
#     clang-19    LLVM 19.1.7  |  upstream LLVM release tarballs
#     clang-20    LLVM 20.1.8  |
#     clang-21    LLVM 21.1.8 /
#     all         all of the above
#
# CONFIGURATION (all optional; export before running):
#
#     SWEEP_TOOLCHAINS_DIR  install folder, about 60 GB once everything is in
#                           (default: ${HOME}/zendnnl_compiler_sweep_toolchains)
#     JOBS                  parallel jobs for the GCC and libomp builds (default: nproc)
#     CMAKE                 cmake for the libomp builds (default: cmake on PATH)
#
# NEEDS: curl, sha256sum, tar, xz, make, a host C/C++ compiler and ninja;
# apt-get and dpkg for clang-14, whose package must depend on libllvm14 and
# libclang-cpp14 already installed on the host at the same version.
#
# A component that is already installed is not downloaded or built again, so
# re-running only refreshes its bin/ links and runtime settings. Every
# download is checked against the SHA-256 pinned below, and one that does not
# match stops the install.
#
# DEFAULTS: GCC 14 and 15 get the defaults Ubuntu patches into its own GCC
# (linker --as-needed and --hash-style=gnu, _FORTIFY_SOURCE=2 when optimizing,
# -fstack-clash-protection, -Wformat -Wformat-security), through their specs.
#
# RUNTIMES: every compiler links its own runtime, without LD_LIBRARY_PATH.
#   - GCC 14 and 15 add a RUNPATH to their own libstdc++, libgcc_s and libgomp,
#     which are newer than the host's.
#   - Clang uses the host's newest GCC libstdc++, like the distribution clang.
#   - LLVM 17-21 get their release's own libomp. The tarballs ship none that
#     works: 19-21 have no OpenMP, 17 only omp.h, and 18's libomp.so is found
#     after /lib, so -lomp would pick up an older host copy. Each clang adds a
#     RUNPATH to its libomp to every binary it links.
#   - Clang 14 adds a RUNPATH to the libomp extracted with it; otherwise
#     binaries load /lib's libomp.so.5, which can come from another LLVM.
#
# Exit code: 0 if every component installed, non-zero at the first failure.
# *******************************************************************************

set -euo pipefail

TC="${SWEEP_TOOLCHAINS_DIR:-${HOME}/zendnnl_compiler_sweep_toolchains}"
JOBS="${JOBS:-$(nproc)}"
ALL_COMPONENTS=(gcc-14 gcc-15 clang-14 clang-17 clang-18 clang-19 clang-20 clang-21)

declare -A GCC_VERSION=([14]=14.4.0 [15]=15.1.0)
declare -A LLVM_VERSION=([17]=17.0.6 [18]=18.1.8 [19]=19.1.7 [20]=20.1.8 [21]=21.1.8)
declare -A LLVM_ASSET=(
  [17]=clang+llvm-17.0.6-x86_64-linux-gnu-ubuntu-22.04.tar.xz
  [18]=clang+llvm-18.1.8-x86_64-linux-gnu-ubuntu-18.04.tar.xz
  [19]=LLVM-19.1.7-Linux-X64.tar.xz
  [20]=LLVM-20.1.8-Linux-X64.tar.xz
  [21]=LLVM-21.1.8-Linux-X64.tar.xz
)
# SHA-256 of every file fetch() downloads, so a corrupted or replaced download
# stops the install. GCC's download_prerequisites checks its own downloads, and
# apt the clang-14 packages.
declare -A SHA256=(
  [gcc-14.4.0.tar.xz]=752b6f567beac83159c77a7680b1316bdd784738bff9a9d070112c09da90f6d9
  [gcc-15.1.0.tar.xz]=e2b09ec21660f01fecffb715e0120265216943f038d0e48a9868713e54f06cea
  [clang+llvm-17.0.6-x86_64-linux-gnu-ubuntu-22.04.tar.xz]=884ee67d647d77e58740c1e645649e29ae9e8a6fe87c1376be0f3a30f3cc9ab3
  [clang+llvm-18.1.8-x86_64-linux-gnu-ubuntu-18.04.tar.xz]=54ec30358afcc9fb8aa74307db3046f5187f9fb89fb37064cdde906e062ebf36
  [LLVM-19.1.7-Linux-X64.tar.xz]=4a5ec53951a584ed36f80240f6fbf8fdd46b4cf6c7ee87cc2d5018dc37caf679
  [LLVM-20.1.8-Linux-X64.tar.xz]=1ead36b3dfcb774b57be530df42bec70ab2d239fbce9889447c7a29a4ddc1ae6
  [LLVM-21.1.8-Linux-X64.tar.xz]=b3b7f2801d15d50736acea3c73982994d025b01c2f035b91ae3b49d1b575732b
  [openmp-17.0.6.src.tar.xz]=74334cbb4dc8b73a768448a7561d5a3540404940b2267b1fb9813a6464b320de
  [cmake-17.0.6.src.tar.xz]=807f069c54dc20cb47b21c1f6acafdd9c649f3ae015609040d6182cab01140f4
  [openmp-19.1.7.src.tar.xz]=bd7e6901ab086fd268750363017935fd4a717c153dad3c2aab86cb0140d9e3fe
  [cmake-19.1.7.src.tar.xz]=11c5a28f90053b0c43d0dec3d0ad579347fc277199c005206b963c19aae514e3
  [openmp-20.1.8.src.tar.xz]=b21c04ee9cbe56e200c5d83823765a443ee6389bbc3f64154c96e94016e6cee9
  [cmake-20.1.8.src.tar.xz]=3319203cfd1172bbac50f06fa68e318af84dcb5d65353310c0586354069d6634
  [openmp-21.1.8.src.tar.xz]=856b023748b41ac7b2c83fd8e9f765ff48a4df2fe6777d2811ef7c7ed8f2f977
  [cmake-21.1.8.src.tar.xz]=85735f20fd8c81ecb0a09abb0c267018475420e93b65050cc5b7634eab744de9
)

usage() {
  cat <<EOF
usage: $(basename "$0") COMPONENT...

  COMPONENT  ${ALL_COMPONENTS[*]} or all
  -h, --help show this help

Installs into \$SWEEP_TOOLCHAINS_DIR (default: \$HOME/zendnnl_compiler_sweep_toolchains).
EOF
}

sha256_of() { sha256sum "$1" | cut -d' ' -f1; }

fetch() {  # fetch <url> <file>
  local want="${SHA256[$(basename "$2")]:-}" got
  [ -n "${want}" ] || { echo "error: no SHA-256 pinned for $(basename "$2")" >&2; return 1; }
  if [ -s "$2" ]; then
    [ "$(sha256_of "$2")" = "${want}" ] && return 0
    echo "warning: $2 does not match its pinned SHA-256; downloading it again" >&2
    rm -f "$2"
  fi
  curl -fL --retry 3 -o "$2.part" "$1"
  got="$(sha256_of "$2.part")"
  if [ "${got}" != "${want}" ]; then
    rm -f "$2.part"
    echo "error: $1 has SHA-256 ${got}, expected ${want}" >&2
    return 1
  fi
  mv "$2.part" "$2"
}

install_gcc() {
  local major="$1" ver="${GCC_VERSION[$1]}"
  local prefix="${TC}/gcc-${ver}" bld="${TC}/src/build-gcc-${ver}" libdir specs t
  if [ ! -x "${prefix}/bin/g++-${major}" ]; then
    fetch "https://ftp.gnu.org/gnu/gcc/gcc-${ver}/gcc-${ver}.tar.xz" "${TC}/downloads/gcc-${ver}.tar.xz"
    rm -rf "${TC}/src/gcc-${ver}" "${bld}"
    tar -xJf "${TC}/downloads/gcc-${ver}.tar.xz" -C "${TC}/src"
    (cd "${TC}/src/gcc-${ver}" && ./contrib/download_prerequisites)
    mkdir -p "${bld}"
    # Configured like Ubuntu's own GCC packages, so it differs from the host's
    # gcc-11/12/13 by version rather than by defaults.
    (cd "${bld}" && "${TC}/src/gcc-${ver}/configure" \
      --prefix="${prefix}" --program-suffix="-${major}" \
      --build=x86_64-linux-gnu --host=x86_64-linux-gnu --target=x86_64-linux-gnu \
      --enable-languages=c,c++ --disable-multilib --enable-multiarch --disable-bootstrap \
      --enable-checking=release --enable-default-pie --enable-default-ssp \
      --enable-shared --enable-threads=posix --enable-clocale=gnu --enable-__cxa_atexit \
      --enable-libstdcxx-time=yes --enable-gnu-unique-object --enable-linker-build-id \
      --with-default-libstdcxx-abi=new --with-system-zlib --enable-cet --disable-werror)
    make -C "${bld}" -j"${JOBS}"
    make -C "${bld}" install
  fi
  # A "specs" file in the libdir replaces the built-in specs wholesale, so it
  # is the full dump with additions: the rpath to this GCC's runtime, and the
  # defaults Ubuntu patches into its GCC (linker --as-needed and
  # --hash-style=gnu; _FORTIFY_SOURCE=2 when optimizing,
  # -fstack-clash-protection, -Wformat -Wformat-security), so this GCC differs
  # from the host's by version only.
  specs="$(dirname "$("${prefix}/bin/gcc-${major}" -print-libgcc-file-name)")/specs"
  rm -f "${specs}"
  libdir="$(dirname "$("${prefix}/bin/g++-${major}" -print-file-name=libstdc++.so)")"
  libdir="$(cd "${libdir}" && pwd)"
  "${prefix}/bin/gcc-${major}" -dumpspecs | awk \
    -v link=" %{!static:-rpath ${libdir}} %{!fsanitize=*:--as-needed} --hash-style=gnu" \
    -v cc1=" %{!fno-stack-clash-protection:-fstack-clash-protection} %{!Wno-format:%{!Wno-format-security:-Wformat -Wformat-security}}" \
    -v cpp=" %{O*:%{!O0:%{!D_FORTIFY_SOURCE*:%{!U_FORTIFY_SOURCE:-D_FORTIFY_SOURCE=2}}}}" \
    '{ print }
     /^\*link:$/               { getline; print $0 link }
     /^\*cc1_options:$/        { getline; print $0 cc1 }
     /^\*cpp_unique_options:$/ { getline; print $0 cpp }' > "${specs}.part"
  [ "$(grep -cF -e "-rpath ${libdir}" -e "-fstack-clash-protection}" -e "-D_FORTIFY_SOURCE=2}" "${specs}.part")" -eq 3 ]
  mv "${specs}.part" "${specs}"
  for t in gcc g++ cpp gcc-ar gcc-nm gcc-ranlib; do
    ln -sfn "${prefix}/bin/${t}-${major}" "${TC}/bin/${t}-${major}"
  done
  echo "installed gcc $("${TC}/bin/gcc-${major}" -dumpfullversion) in ${prefix}"
}

# Clang 14 reads no config file next to its binary (LLVM 16+ does), so
# clang-14 and clang++-14 are wrappers that pass the one adding the libomp
# RUNPATH with --config. They keep the name the compiler was called by, which
# selects C or C++ mode as the symlinks did.
install_clang14_ubuntu() {
  local prefix="${TC}/clang-14-ubuntu" dl="${TC}/downloads/clang-14-ubuntu" deb t
  local llvm="${prefix}/usr/lib/llvm-14"
  if [ ! -x "${llvm}/bin/clang" ]; then
    mkdir -p "${dl}" "${prefix}"
    (cd "${dl}" && apt-get download clang-14 libclang-common-14-dev libomp-14-dev libomp5-14)
    for deb in "${dl}"/*.deb; do dpkg -x "${deb}" "${prefix}"; done
  fi
  [ -e "${llvm}/lib/libomp.so.5" ]
  echo "-Wl,-rpath,${llvm}/lib" > "${prefix}/sweep-rpath.cfg"
  for t in clang-14 clang++-14; do
    rm -f "${TC}/bin/${t}"
    printf '#!/usr/bin/env bash\nexec -a "$0" "%s" --config "%s" "$@"\n' \
      "${llvm}/bin/clang" "${prefix}/sweep-rpath.cfg" > "${TC}/bin/${t}"
    chmod 755 "${TC}/bin/${t}"
  done
  echo "installed clang $("${TC}/bin/clang-14" --version | sed -n 's/.*clang version \([0-9.]*\).*/\1/p') in ${prefix}"
}

# Put the release's own libomp in clang's runtime dir, which the driver
# searches before the system dirs, and add a RUNPATH to that dir to every link
# through a config file next to the binary. CMake links OpenMP by the full path
# of libomp.so without -fopenmp, so the driver's own OpenMP rpath
# (-frtlib-add-rpath) would not apply, and the binary would load the first
# libomp.so on the host instead.
install_libomp() {
  local major="$1" ver="$2" prefix="$3"
  local rt="${prefix}/lib/clang/${major}/lib/x86_64-unknown-linux-gnu"
  local inc="${prefix}/lib/clang/${major}/include"
  local src="${TC}/src/openmp-${ver}" stage="${TC}/src/openmp-${ver}-install" f
  mkdir -p "${rt}"
  if [ ! -e "${rt}/libomp.so" ]; then
    if [ -f "${prefix}/lib/libomp.so" ]; then
      cp "${prefix}/lib/libomp.so" "${rt}/libomp.so"
    else
      for f in openmp cmake; do
        fetch "https://github.com/llvm/llvm-project/releases/download/llvmorg-${ver}/${f}-${ver}.src.tar.xz" \
              "${TC}/downloads/${f}-${ver}.src.tar.xz"
      done
      rm -rf "${src}" "${stage}"
      mkdir -p "${src}"
      tar -xJf "${TC}/downloads/openmp-${ver}.src.tar.xz" -C "${src}"
      tar -xJf "${TC}/downloads/cmake-${ver}.src.tar.xz" -C "${src}"
      mv "${src}/openmp-${ver}.src" "${src}/openmp"
      mv "${src}/cmake-${ver}.src" "${src}/cmake"
      "${CMAKE:-cmake}" -S "${src}/openmp" -B "${src}/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${stage}" \
        -DCMAKE_C_COMPILER="${prefix}/bin/clang" -DCMAKE_CXX_COMPILER="${prefix}/bin/clang++" \
        -DOPENMP_ENABLE_LIBOMPTARGET=OFF -DLIBOMP_OMPD_SUPPORT=OFF \
        -DLIBOMP_INSTALL_ALIASES=OFF -DOPENMP_ENABLE_TESTING=OFF
      "${CMAKE:-cmake}" --build "${src}/build" -j"${JOBS}"
      "${CMAKE:-cmake}" --install "${src}/build"
      cp "$(readlink -f "${stage}/lib/libomp.so")" "${rt}/libomp.so"
      for f in "${stage}"/include/*.h; do cp "${f}" "${inc}/"; done
    fi
  fi
  echo "-Wl,-rpath,${rt}" > "${prefix}/bin/clang.cfg"
  echo "-Wl,-rpath,${rt}" > "${prefix}/bin/clang++.cfg"
  [ -f "${inc}/omp.h" ]
}

install_llvm() {
  local major="$1" ver="${LLVM_VERSION[$1]}" asset="${LLVM_ASSET[$1]}"
  local prefix="${TC}/llvm-${ver}"
  if [ ! -x "${prefix}/bin/clang" ]; then
    fetch "https://github.com/llvm/llvm-project/releases/download/llvmorg-${ver}/${asset}" \
          "${TC}/downloads/${asset}"
    rm -rf "${prefix}.part"
    mkdir -p "${prefix}.part"
    tar -xJf "${TC}/downloads/${asset}" -C "${prefix}.part" --strip-components=1
    mv "${prefix}.part" "${prefix}"
  fi
  install_libomp "${major}" "${ver}" "${prefix}"
  ln -sfn "${prefix}/bin/clang" "${TC}/bin/clang-${major}"
  ln -sfn "${prefix}/bin/clang" "${TC}/bin/clang++-${major}"
  echo "installed clang ${ver} in ${prefix}"
}

[ "$#" -gt 0 ] || { usage >&2; exit 1; }
components=()
for c in "$@"; do
  case "${c}" in
    -h|--help) usage; exit 0 ;;
    all) components+=("${ALL_COMPONENTS[@]}") ;;
    gcc-14|gcc-15|clang-14|clang-1[7-9]|clang-2[01]) components+=("${c}") ;;
    *) echo "error: unknown component ${c}" >&2; usage >&2; exit 1 ;;
  esac
done

mkdir -p "${TC}/downloads" "${TC}/src" "${TC}/bin"
for c in "${components[@]}"; do
  case "${c}" in
    gcc-*)    install_gcc "${c#gcc-}" ;;
    clang-14) install_clang14_ubuntu ;;
    clang-*)  install_llvm "${c#clang-}" ;;
  esac
done
