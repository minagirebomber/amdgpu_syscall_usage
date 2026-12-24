CC         := gcc
HIPCC      := /opt/rocm/bin/hipcc
BUNDLER    := /opt/rocm/llvm/bin/clang-offload-bundler

# ファイル名（環境に合わせて変更）
C_SRC      := kfdq.c
C_HDR      := aql_dispatch.h
HIP_SRC    := write_u32.hip

# 中間・成果物
C_OBJ      := $(C_SRC:.c=.o)
HIP_OBJ    := $(HIP_SRC).o
HIP_ELF    := $(basename $(HIP_SRC)).elf
TARGET     := kfdq

# フラグ
CFLAGS     := -O2 -Wall -Wextra
HIPFLAGS   := --genco --offload-arch=gfx1032 -O2
BUNDLE_TGT := hipv4-amdgcn-amd-amdhsa--gfx1032

.PHONY: all clean

all: $(TARGET) $(HIP_ELF)

# Cソース（ヘッダ変更時も再コンパイル）
$(C_OBJ): $(C_SRC) $(C_HDR)
	$(CC) $(CFLAGS) -c $< -o $@

# HIP -> オフロードバンドル済みオブジェクト
$(HIP_OBJ): $(HIP_SRC) $(C_HDR)
	$(HIPCC) $(HIPFLAGS) $< -o $@

# アンバンドルして .elf 抽出
$(HIP_ELF): $(HIP_OBJ)
	$(BUNDLER) --unbundle --type=o \
		--input=$< \
		--targets=$(BUNDLE_TGT) \
		--output=$@

# C実行ファイルのリンク（不要なら all から $(TARGET) を外す）
$(TARGET): $(C_OBJ)
	$(CC) $(CFLAGS) $^ -o $@

clean:
	rm -f $(C_OBJ) $(HIP_OBJ) $(HIP_ELF) $(TARGET)
