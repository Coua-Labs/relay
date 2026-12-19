# Feature 6 verification

The private branch starts at Feature 5 commit `75ef8e0`. The Windows and Ubuntu launchers and the Python wheel were built from `79c1c7461dff149bbdeb418e5b146fd7d8c60cc5`. The pinned worker image, prior releases, and existing enrollment files were retained. Drive reported matching hashes and owner-only permissions. [Private release](https://drive.google.com/drive/folders/13e9VGboXo68YJ5mY8A9lo0QdijDhf2Nf)

| Release file | SHA-256 |
| --- | --- |
| `SE315-Setup.exe` | `5f428de6947fb8e006f9de3365cb76c1aff488b91c51390299c02c9cf5b8d1c2` |
| `SE315-Ubuntu-x64.run` | `2bdcc6f0ba056cf1476dc6303463921b6381aae27e75022d7bf4aac25f6f839d` |
| `gpu_pool-0.1.0-py3-none-any.whl` | `5810e5ddb9bf5ba2e4fc02a12818d00931346c61e7aa6f2113c5461d6f2b8b81` |

## Notebook and shared GPU

The example notebook ran outside the checkout in a clean Python 3.11 Jupyter kernel with the installed wheel. The lab forwarded the installed Ubuntu host's loopback app controller over SSH so the Windows kernel and the test browser could reach it. Both prepared Ubuntu VMs installed the shipped artifact from private HTTPS. Their workers shared one physical RTX 5060 Ti. CUDA startup was staggered.

The GUI and notebook reported coordinator job `4b253a7e40c8f2f33b87a47f`. The guest pasted one pairing item, previewed the submitted job, and clicked **Lend when free**. Both workers accepted two receipts. The same notebook handle could reconnect after completion without launching another job.

The submitted dataset contained 16 distinct, pretokenized rows about a violet harbor compass. Its fingerprint was `1d0d10be932b373bef75ab68f2ede33de3a52f6cab1d353b6d463698bfd979fa`. The submitted adapter initialized A to 0.001 and B to -0.002. Its SHA-256 was `d9c5d517d33fba324fc70a0e7195219d99050d70c41f6032474860ea4c18b647`. The manifest recorded a learning rate of 0.0002. Both commits used their original eight consecutive rows, split 4 + 4. The valid-target totals were 112 and 118.

Receipt replay reproduced the adapter and AdamW state bit for bit. The initial audit compared optimizer slots in a different parameter order. Replaying in the durable checkpoint's parameter order verified all slots without changing optimizer or tensor tolerances. A fresh Python process loaded the standard PEFT export and reproduced the recorded FP32 CPU evaluation. Recorded loss was 6.4433622360 and reloaded loss was 6.4433636665. [Shared checkpoint evidence](../../installer/evidence/feature6/shared-result.json)

## Source scanning

The installed Windows app's scanner found two candidates in an ambiguous folder using different import aliases and receiver names. The execution sentinel stayed absent and both source hashes were unchanged. [Scanner evidence](../../installer/evidence/feature6/scan-result.json)

## Windows shortcut

The final Windows installer ran from Downloads. Its installed Start shortcut opened a byte-identical copy and completed two optimized local solo updates with one worker and prefetch on in 60.12 seconds. SQLite recorded exactly two host receipts. Earlier attempts had Docker startup failures and a test harness visibility timeout. The packaged notebook and separate script verification used the prepared Ubuntu controller. The Windows shortcut test used the existing optimized solo preset. [Windows result](../../installer/evidence/feature6/windows-solo-result.json)

## Standalone script and matched reference

`train.py` ran outside the checkout using the installed wheel. It submitted eight rows about a striped brass lantern to the installed Ubuntu host in solo mode. The original client timed out while the app continued. Running the same script again recovered job `f08cd0d263a57f34b30b3cf4` with one committed host receipt and the exported adapter. The dataset fingerprint was `1c6a66581f64213f564bed6797f358b9ff578af93bd0c9c4d6478711a3fdf2ef`. A fresh Python process reloaded the adapter and reproduced the loss of 5.8131022453.

The client rejected a stock Trainer with a custom `compute_loss_func` before submission. A stock CPU Trainer reference exceeded the existing tolerance. Its first reported failing tensor had a maximum absolute difference of 8.30e-5. We kept that result and the prior documented strict cross-device parity result. A separate matched update ran all eight original rows and the submitted adapter directly on the same physical RTX in the pinned worker image, with the submitted 0.0002 learning rate, FP32 microbatch 1 and 112 valid targets. It matched the exported adapter bit for bit at the unchanged atol 1e-5 and rtol 1e-4. [Script evidence](../../installer/evidence/feature6/script-result.json) · [Matched GPU comparison](../../installer/evidence/feature6/matched-gpu-result.json) · [Prior cross-device result](FULLSPEED_WAN_RESULTS.md)

[Supported settings and example instructions](../NOTEBOOK.md)
