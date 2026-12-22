inspect-libri-volume:
	modal shell src/voice/prepare_libri_data.py::inspect_libri

test-dataset:
	modal run -i tests/modal_test_dataset.py::test_dataset

test-dataloader-batch:
	modal run -i tests/modal_test_dataset.py::test_dataloader_batch