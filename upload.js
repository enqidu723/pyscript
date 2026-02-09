function uploadFile() {

  const fileInput = document.getElementById('fileInput');


  const file = fileInput.files[0];


  const formData = new FormData();


  formData.append('file', file);


  fetch('/upload', {


    method: 'POST',


    body: formData


  })


  .then(response => response.json())


  .then(data => {


    if (data.success) {


      alert('File uploaded successfully');


    } else {


      alert('File upload failed');


    }


  })


  .catch(error => {


    console.error('Error:', error);


    alert('File upload error');


  });


}