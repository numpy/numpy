Faster batches of short real vector dot products
------------------------------------------------
`numpy.vecdot` can now process batches of length-three and length-four
``float32`` vectors faster on builds with CBLAS. Batches of ``float64``
vectors with a non-unit positive core stride also benefit.
